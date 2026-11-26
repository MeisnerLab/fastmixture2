"""Regression tests for entry-level cross-validation."""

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
    calledToLikelihood,
    cudaSession,
    foldMask,
    makeFixture,
    makeLikelihoodFixture,
    packGenotypes,
    referenceEmMap,
    writeBeagle,
    writePlink,
)
from scipy.optimize import minimize_scalar
from scipy.special import xlogy

from fastmixture2 import defaults, functions, gpu, kernels, plink, shared, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.kernels import isFoldMasked, isMemoryMapped, maskFold, packedGenotypes
from fastmixture2.main import buildParser

M, N, K, G, P, Q, BLOCK = makeFixture()


### Build one population with called and one-hot likelihood observations
def singlePopulation(N=37):
    rng = np.random.default_rng(571)
    f = np.linspace(0.3, 0.7, 29)
    x = rng.binomial(2, np.broadcast_to(f[:, None], (f.size, N))).astype(np.uint8)
    x[::5, ::7] = 9
    return x, kernels.likelihoodData(calledToLikelihood(x))


### Check cross validation
class CrossValidationTest(unittest.TestCase):
    def test_entry_cv_masks_each_observation_once_and_matches_dense_truth(self):
        idx = np.arange(103) % N
        geno = G[:37, idx].copy()
        p, q = P[:37].copy(), Q[idx]
        p[0], geno[0] = 1e-12, 0
        p[1], geno[1] = 0.5 + 1e-6, 1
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

            h = 2.0 * (p @ q.T)[held]
            d = geno[held].astype(np.float64)
            dev_dec = np.sum(xlogy(d, d / h) + xlogy(2 - d, (2 - d) / (2 - h)))
            dev_pack = kernels.devianceFold(packed, p, q, fold, folds, seed)
            np.testing.assert_allclose(dev_pack[0], dev_dec, rtol=1e-12, atol=1e-11)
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
        a = np.where(called, dense / h, 0.0)
        b = np.where(called, (2.0 - dense) / (1.0 - h), 0.0)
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

    def test_likelihood_cv_excludes_only_uniform_pairs_and_preserves_full_score(self):
        _, gl, pl, ql = makeLikelihoodFixture(M=13, N=7, K=3)
        L = gl["data"]
        flat = np.float32(1 / 3)
        L[0], L[:, 0], L[::3, ::2] = flat, flat, flat
        L[2, 1] = (flat, np.nextafter(flat, np.float32(1)), flat)
        info = np.ptp(L, axis=2) != 0
        h = pl @ ql.T
        raw = L.astype(np.float64)
        v = raw[..., 0] * (1 - h) ** 2
        v += 2 * raw[..., 1] * h * (1 - h) + raw[..., 2] * h**2
        constant = np.log(float(flat)) * np.count_nonzero(~info)
        self.assertAlmostEqual(kernels.loglike(gl, pl, ql), np.log(v[info]).sum() + constant)
        pad = np.full((17, 7, 3), flat, np.float32)
        padded = kernels.likelihoodData(np.concatenate((L, pad)))
        pp = np.concatenate((pl, np.full((17, 3), 0.4)))
        score, count = 0.0, 0
        for fold in range(5):
            held = foldMask(info.shape, fold, 5, 1881)
            train = info & ~held
            X, nrm = maskFold(gl, fold, 5, 1881)
            XP, nrm_pad = maskFold(padded, fold, 5, 1881)
            np.testing.assert_array_equal(nrm, 2.0 * train.sum(axis=0))
            np.testing.assert_array_equal(nrm_pad, nrm)
            self.assertEqual(nrm[0], 0)
            dev, n = kernels.devianceFold(gl, pl, ql, fold, 5, 1881)
            self.assertEqual(n, np.count_nonzero(info & held))
            self.assertAlmostEqual(dev, -np.log(v[info & held]).sum(), delta=1e-11)
            dev_pad, n_pad = kernels.devianceFold(padded, pp, ql, fold, 5, 1881)
            self.assertEqual(n_pad, n)
            self.assertAlmostEqual(dev_pad, dev, delta=1e-11)
            self.assertEqual(kernels.stoppingCount(X, nrm), train.sum())
            self.assertEqual(kernels.stoppingCount(XP, nrm_pad), train.sum())
            score += dev
            count += n
        self.assertEqual(count, info.sum())
        self.assertAlmostEqual(score, -np.log(v[info]).sum(), delta=1e-11)

        # Grouped fold logs preserve extreme low-probability triplets without underflow
        rng = np.random.default_rng(79)
        m, n, k = 37, 43, 5
        Le = rng.uniform(0.05, 1.0, (m, n, 3)).astype(np.float32)
        Le /= Le.sum(axis=2, keepdims=True)
        Le[::3, ::5] = np.array([1e-35, 0.0, 0.0], dtype=np.float32)
        Le[1::4, 1::6] = np.array([0.0, 0.0, 1e-35], dtype=np.float32)
        Le[::7, ::9] = np.float32(1 / 3)
        pe = rng.uniform(0.01, 0.99, (m, k))
        qe = rng.dirichlet(np.ones(k), n)
        res = np.zeros(2)
        shared.likelihoodFold(Le, pe, qe, res, 1, 3, 71)
        l0, l1, l2 = Le.astype(np.float64).transpose(2, 0, 1)
        he = np.clip(pe @ qe.T, 1e-5, 1.0 - 1e-5)
        ue = 1.0 - he
        den = np.maximum(l0 * ue * ue + 2.0 * l1 * he * ue + l2 * he * he, 1e-300)
        keep = foldMask((m, n), 1, 3, 71) & (np.ptp(Le, axis=2) != 0)
        self.assertEqual(int(res[1]), int(keep.sum()))
        self.assertAlmostEqual(float(res[0]), float(-np.log(den[keep]).sum()), places=9)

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
        self.assertNotIn("Allele frequencies", text)
        self.assertNotIn("SVD passes:", text)
        self.assertIn("Cross-validation error (SD):", text)
        self.assertNotIn("Initial log-likelihood:", text)
        self.assertNotIn("Mini-batch QN warm-up", text)
        self.assertTrue(any((row.startswith("CV fold 1:") for row in runtime)))
        for fold in range(1, 4):
            self.assertNotIn(f"CV fold {fold}: Allele frequencies", runtime)
            self.assertFalse(any(row.startswith(f"CV fold {fold}: SVD ") for row in runtime))
            self.assertEqual(
                sum(row.startswith(f"CV fold {fold}: ALS iterations: ") for row in runtime), 1
            )
        self.assertNotIn("ALS iterations:", text)
        self.assertTrue(np.isfinite(res["avg"]))
        self.assertTrue(np.isfinite(res["std"]))
        self.assertGreaterEqual(res["avg"], 0.0)

    def test_cli_cv_selects_fast_and_exact_initialization(self):
        geno = G[:40, :20]
        parser = buildParser()
        seen = []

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

    def test_exact_cv_forwards_scratch_iter_and_tole_to_folds(self):
        _, gl, _, _ = makeLikelihoodFixture(M=M, N=N, K=K)
        for X in (packGenotypes(G), gl):
            for cuda in (False, True):
                with (
                    self.subTest(gl=kernels.isLikelihood(X), cuda=cuda),
                    tempfile.TemporaryDirectory() as dr,
                    patch.object(
                        utils, "initializeUnsupervised", return_value=(P.copy(), Q.copy())
                    ) as init,
                    patch.object(
                        functions,
                        "hybridRun",
                        return_value=dict(
                            conv=True, status="converged", iter=1, cv_dev=1.0, cv_count=1
                        ),
                    ),
                    redirect_stdout(StringIO()),
                ):
                    run = dict(cv=2, gpu=cuda, scratch=dr, iter=17, tole=1e-7)
                    app.cvRun(X, None, None, np.full(N, 2.0 * M), K, np.random.default_rng(81), run)
                    self.assertEqual(init.call_count, 2)
                    for call in init.call_args_list:
                        self.assertEqual(call.kwargs["run"]["scratch"], dr)
                        self.assertEqual(call.kwargs["run"]["iter"], 17)
                        self.assertEqual(call.kwargs["run"]["tole"], 1e-7)

    def test_mapped_cpu_cv_reuses_scratch_and_scores_both_fold_paths(self):
        x = G[:53, :31].copy()
        x[::11, ::7] = 9
        m, n = x.shape
        B = packGenotypes(x)["data"]
        X = packedGenotypes(plink.packedFiles((B[:23], B[23:])), n)
        fit = functions.hybridRun
        seed = int(np.random.default_rng(81).integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
        run = dict(cv=2, iter=3, check=10, tole=1e-10)
        for lazy in (False, True):
            scores = []

            def fitFold(D, p, q, q_nrm, *args):
                held = foldMask(x.shape, len(scores), 2, seed)
                train = np.where(held, 9, x)
                self.assertEqual(isFoldMasked(D), lazy)
                np.testing.assert_array_equal(
                    _unpack({**D, "data": plink.takeRows(D["data"], np.arange(m))}), train
                )
                np.testing.assert_array_equal(q_nrm, 2.0 * (train != 9).sum(axis=0))
                res = fit(D, p, q, q_nrm, *args)
                held &= x != 9
                d, h = x[held].astype(float), 2 * (p @ q.T)[held]
                scores.append(np.mean(xlogy(d, d / h) + xlogy(2 - d, (2 - d) / (2 - h))))
                return res

            with (
                self.subTest(lazy=lazy),
                tempfile.TemporaryFile(buffering=0) as out,
                redirect_stdout(StringIO()),
                patch.object(functions, "hybridRun", new=fitFold),
                patch.object(
                    utils, "_scratchFile", return_value=out, side_effect=OSError if lazy else None
                ) as scratch,
            ):
                res = app.cvRun(X, P[:m], Q[:n], None, K, np.random.default_rng(81), run)
                scratch.assert_called_once()
                self.assertEqual(out.closed, not lazy)
                self.assertEqual(len(scores), 2)
                np.testing.assert_allclose(
                    [res["avg"], res["std"]], [np.mean(scores), np.std(scores)], rtol=0, atol=1e-12
                )

    def test_exact_cv_initialization_ignores_held_out_entries(self):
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
        with (
            patch.object(defaults, "ALS_MAX_ITERATIONS", 5),
            patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
        ):
            for m in (73, 23):
                with self.subTest(markers=m), patch.object(defaults, "INITIALIZATION_MARKERS", m):
                    p_a, q_a = utils.initializeUnsupervised(
                        a, 3, np.random.default_rng(312), strict=False
                    )
                    p_b, q_b = utils.initializeUnsupervised(
                        b, 3, np.random.default_rng(312), strict=False
                    )
                    self.assertEqual((p_a.shape, q_a.shape), ((73, 3), (31, 3)))
                    self.assertTrue(np.all(np.isfinite(p_a)) and np.all(np.isfinite(q_a)))
                    np.testing.assert_allclose(p_a, p_b, atol=1e-12, rtol=0.0)
                    np.testing.assert_allclose(q_a, q_b, atol=1e-12, rtol=0.0)

    def test_entry_cv_warm_starts_are_isolated(self):
        geno = G.copy()
        p0, q0 = P.copy(), Q.copy()
        runtime = []
        seen = []

        def fit(_X, p, q, _q_nrm, _y, _run):
            np.testing.assert_array_equal(p, p0)
            np.testing.assert_array_equal(q, q0)
            self.assertFalse(np.shares_memory(p, p0))
            self.assertFalse(np.shares_memory(q, q0))
            seen.append((p, q))
            p[0, 0] = 0.25
            return {"like": 0.0, "iter": 0, "conv": True}

        with (
            patch.object(functions, "hybridRun", side_effect=fit),
            patch.object(
                utils, "initializeRandom", side_effect=AssertionError("Reinitialized fold")
            ),
        ):
            res = app.cvRun(
                packGenotypes(geno),
                p0,
                q0,
                None,
                K,
                np.random.default_rng(89),
                {
                    "iter": 2,
                    "tole": 0.0,
                    "check": 10,
                    "cv": 3,
                    "random_init": True,
                    "log": runtime.append,
                },
            )
        self.assertEqual(len({id(x[0]) for x in seen}), 1)
        self.assertEqual(len({id(x[1]) for x in seen}), 1)
        np.testing.assert_array_equal(p0, P)
        np.testing.assert_array_equal(q0, Q)
        self.assertIn("CV initialization: Full-data P/Q warm start (approximate)", runtime)
        self.assertTrue(np.isfinite(res["avg"]))

    def test_exact_cv_random_starts_bypass_svd_and_are_independent(self):
        x, gl = singlePopulation(N=17)
        for g in (packGenotypes(x), gl):
            starts = []

            def fit(_X, p, q, _q_nrm, _y, _run):
                starts.append((p.copy(), q.copy()))
                return {"conv": True, "status": "converged", "iter": 0}

            with (
                self.subTest(likelihood=kernels.isLikelihood(g)),
                patch.object(functions, "hybridRun", side_effect=fit),
                patch.object(kernels, "devianceFold", return_value=(2.0, 1)),
                patch.object(utils, "initializeRandom", wraps=utils.initializeRandom) as init,
                patch.object(
                    utils, "initializeUnsupervised", side_effect=AssertionError("Ran SVD")
                ),
                redirect_stdout(StringIO()),
            ):
                for _ in range(2):
                    res = app.cvRun(
                        g,
                        None,
                        None,
                        None,
                        3,
                        np.random.default_rng(71),
                        {"cv": 3, "iter": 1, "tole": 0.0, "check": 10, "random_init": True},
                    )
                    self.assertTrue(res["conv"])
                self.assertEqual(init.call_count, 6)
            for a, b in zip(starts[:3], starts[3:]):
                np.testing.assert_array_equal(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])
            for a, b in zip(starts, starts[1:3]):
                self.assertFalse(np.array_equal(a[0], b[0]))
                self.assertFalse(np.array_equal(a[1], b[1]))

    def test_cv_reports_unsuccessful_fold_termination(self):
        g0, _, p0, q0 = makeLikelihoodFixture(M=23, N=11)
        packed = packGenotypes(g0)
        run = {"cv": 2, "iter": 1, "tole": 0.0, "check": 100, "quiet": True}
        fits = [
            {"conv": True, "status": "converged", "iter": 3},
            {"conv": False, "status": "numerical failure", "iter": 2},
        ]
        out = StringIO()
        with patch.object(functions, "hybridRun", side_effect=fits), redirect_stdout(out):
            res = app.cvRun(packed, p0, q0, np.full(11, 46.0), 3, np.random.default_rng(8419), run)
        self.assertFalse(res["conv"])
        self.assertEqual(res["folds"][1]["status"], "numerical failure")
        self.assertIn("2 (numerical failure)", out.getvalue())


### Verify K=1 against pooled frequencies and independent held-out scores
class SinglePopulationCVTest(unittest.TestCase):
    def test_cli_accepts_single_population_fast_and_exact_cv(self):
        x, gl = singlePopulation()
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            bed, beagle = root / "panel", root / "panel.beagle.gz"
            writePlink(bed, x)
            writeBeagle(beagle, gl["data"])
            for option, src in (("--bfile", bed), ("--beagle", beagle)):
                for exact in (False, True):
                    with self.subTest(input=option, exact=exact):
                        args = parser.parse_args(
                            [option, str(src), "--K", "1", "--cv", "3"]
                            + (["--exact-cv"] if exact else [])
                        )
                        app._validateArgs(args)

    def checkCV(self, cuda):
        x, gl = singlePopulation()
        call = x != 9
        full = np.where(call, x, 0).sum(axis=1) / (2.0 * call.sum(axis=1))
        init = gpu.initializeUnsupervised if cuda else utils.initializeUnsupervised
        fit = functions.hybridRun
        seed, folds = 9301, 3
        s = int(np.random.default_rng(seed).integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
        for X in (packGenotypes(x), gl):
            is_gl = kernels.isLikelihood(X)
            raw = X["data"].copy()
            p0, q0 = init(X, 1, np.random.default_rng(719))
            np.testing.assert_allclose(p0[:, 0], full, atol=4e-8, rtol=0.0)
            np.testing.assert_array_equal(q0, np.ones((x.shape[1], 1)))
            nrm = np.full(x.shape[1], 2.0 * x.shape[0]) if is_gl else 2.0 * call.sum(axis=0)
            for hot in (False, True):
                with self.subTest(cuda=cuda, gl=is_gl, warm=hot):
                    scores = []

                    def refit(D, p, q, q_nrm, y, run):
                        f = len(scores)
                        held = foldMask(x.shape, f, folds, s)
                        train = call & ~held
                        freq = np.where(train, x, 0).sum(axis=1) / (2.0 * train.sum(axis=1))
                        freq = np.clip(freq, 1e-5, 1.0 - 1e-5)
                        np.testing.assert_allclose(
                            p[:, 0], full if hot else freq, atol=4e-8, rtol=0.0
                        )
                        res = fit(D, p, q, q_nrm, y, run)
                        self.assertTrue(res["conv"], res)
                        np.testing.assert_allclose(q, 1.0, atol=2.0 * np.finfo(float).eps, rtol=0.0)
                        np.testing.assert_allclose(p[:, 0], freq, atol=2e-7, rtol=0.0)
                        h = freq[:, None]
                        if is_gl:
                            L = gl["data"].astype(np.float64)
                            v = L[..., 0] * (1.0 - h) ** 2
                            v += 2.0 * L[..., 1] * h * (1.0 - h) + L[..., 2] * h * h
                            held &= call
                            dev, count = -np.log(v[held]).sum(), int(held.sum())
                        else:
                            held &= call
                            d = x[held].astype(np.float64)
                            h = np.broadcast_to(2.0 * h, x.shape)[held]
                            dev = np.sum(
                                d * np.log(np.maximum(d / h, 1e-300))
                                + (2.0 - d) * np.log(np.maximum((2.0 - d) / (2.0 - h), 1e-300))
                            )
                            count = int(held.sum())
                        obs = (
                            (res["cv_dev"], res["cv_count"])
                            if cuda
                            else kernels.devianceFold(X, p, q, f, folds, s)
                        )
                        self.assertEqual(obs[1], count)
                        np.testing.assert_allclose(obs[0] / count, dev / count, atol=2e-7, rtol=0.0)
                        scores.append(dev / count)
                        return res

                    run = {"cv": folds, "iter": 80, "tole": 1e-12, "check": 100, "gpu": cuda}
                    with (
                        patch.object(functions, "hybridRun", side_effect=refit),
                        redirect_stdout(StringIO()),
                    ):
                        res = app.cvRun(
                            X,
                            p0 if hot else None,
                            q0 if hot else None,
                            nrm,
                            1,
                            np.random.default_rng(seed),
                            run,
                        )
                    self.assertTrue(res["conv"])
                    self.assertEqual(len(scores), folds)
                    np.testing.assert_allclose(res["avg"], np.mean(scores), atol=2e-7, rtol=0.0)
                    np.testing.assert_allclose(res["std"], np.std(scores), atol=2e-7, rtol=0.0)
                    np.testing.assert_allclose(p0[:, 0], full, atol=4e-8, rtol=0.0)
                    np.testing.assert_array_equal(q0, np.ones_like(q0))
                    np.testing.assert_array_equal(X["data"], raw)

    def checkBounds(self, cuda):
        init = gpu.initializeUnsupervised if cuda else utils.initializeUnsupervised
        want = np.array([1e-5, 1.0 - 1e-5, 0.5])
        for n in (37, defaults.GPU_SVD_MIN_SAMPLES + 1):
            x = np.zeros((3, n), dtype=np.uint8)
            x[1], x[2] = 2, 9
            L = np.zeros((3, n, 3), dtype=np.float32)
            L[0, :, 0], L[1, :, 2], L[2] = 1.0, 1.0, np.float32(1 / 3)
            for X in (packGenotypes(x), kernels.likelihoodData(L)):
                with self.subTest(cuda=cuda, gl=kernels.isLikelihood(X), N=n):
                    p, q = init(X, 1, np.random.default_rng(715), strict=False)
                    for a in (p, q):
                        self.assertEqual(a.dtype, np.float64)
                        self.assertTrue(a.flags.c_contiguous)
                    self.assertTrue(np.all((p >= 1e-5) & (p <= 1.0 - 1e-5)))
                    self.assertEqual(p[2, 0], 0.5)
                    np.testing.assert_array_less(
                        np.abs(p[:, 0] - want), np.spacing(want.astype(np.float32))
                    )
                    np.testing.assert_array_equal(q, np.ones((n, 1)))

    def checkLikelihoodMLE(self, cuda):
        rng = np.random.default_rng(814)
        u = rng.uniform(0.05, 0.95, (5, 31))
        L = np.stack((u, np.full_like(u, 0.5), 1.0 - u), axis=2).astype(np.float32)
        L /= L.sum(axis=2, keepdims=True)
        X = kernels.likelihoodData(L)
        ref, like = np.empty(5), 0.0
        for m, row in enumerate(L.astype(np.float64)):

            def loss(f):
                return -np.log(
                    row[:, 0] * (1.0 - f) ** 2 + 2.0 * row[:, 1] * f * (1.0 - f) + row[:, 2] * f * f
                ).sum()

            res = minimize_scalar(
                loss, bounds=(1e-5, 1.0 - 1e-5), method="bounded", options={"xatol": 1e-14}
            )
            self.assertTrue(res.success)
            ref[m], like = res.x, like - res.fun
        init = gpu.initializeUnsupervised if cuda else utils.initializeUnsupervised
        p, q = init(X, 1, np.random.default_rng(714))
        run = {"iter": 120, "tole": 1e-12, "check": 100, "quiet": True, "gpu": cuda}
        res = functions.hybridRun(X, p, q, np.full(31, 10.0), None, run)
        self.assertTrue(res["conv"], res)
        np.testing.assert_allclose(q, 1.0, atol=2.0 * np.finfo(float).eps, rtol=0.0)
        np.testing.assert_allclose(p[:, 0], ref, atol=2e-6, rtol=0.0)
        np.testing.assert_allclose(res["like"], like, atol=1e-8, rtol=0.0)
        np.testing.assert_allclose(kernels.loglike(X, p, q), like, atol=1e-8, rtol=0.0)

    def test_single_population_cpu_bounds_and_uncertain_likelihood_mle(self):
        self.checkBounds(False)
        self.checkLikelihoodMLE(False)

    def test_single_population_cuda_bounds_mle_and_large_n_start(self):
        with cudaSession():
            self.checkBounds(True)
            self.checkLikelihoodMLE(True)
            x, gl = singlePopulation(defaults.GPU_SVD_MIN_SAMPLES + 1)
            call = x != 9
            f = np.where(call, x, 0).sum(axis=1) / (2.0 * call.sum(axis=1))
            for X in (packGenotypes(x), gl):
                with self.subTest(gl=kernels.isLikelihood(X)):
                    p, q = gpu.initializeUnsupervised(X, 1, np.random.default_rng(713))
                    self.assertEqual(p.shape, (x.shape[0], 1))
                    np.testing.assert_allclose(p[:, 0], f, atol=4e-8, rtol=0.0)
                    np.testing.assert_array_equal(q, np.ones((x.shape[1], 1)))

    def test_called_and_likelihood_cv_match_single_population_cpu_truth(self):
        self.checkCV(False)

    def test_called_and_likelihood_cv_match_single_population_cuda_truth(self):
        with cudaSession():
            self.checkCV(True)


if __name__ == "__main__":
    unittest.main()
