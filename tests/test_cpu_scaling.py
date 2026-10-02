"""Regression tests for tiled CPU kernels."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import assertValid, blasLikelihoodQ, makeEmFixture, nativeSqpMap, packGenotypes

from fastmixture2 import defaults, functions, kernels, shared, sqp


### Compare tiled CPU maps across storage layouts
class CpuScalingTest(unittest.TestCase):
    def test_tiled_em_matches_marker_reduction(self):
        for K in (2, 5, 10, 16, 17, 128, 255):
            with self.subTest(K=K):
                for kind in ("packed", "decoded", "likelihood"):
                    with self.subTest(kind=kind):
                        G, P, Q, rng = makeEmFixture(kind, 259, 73, K)
                        ids = rng.permutation(P.shape[0]).astype(np.uint32)[:139]
                        weights = rng.integers(1, 5, ids.shape, dtype=np.uint32)
                        for masked in (False,) if kind == "decoded" else (False, True):
                            X = kernels.foldView(G, 0, 5, 1881) if masked else G
                            for fn in (
                                "accelP",
                                "batchP",
                                "batchW",
                                "stepQ",
                                "stepBatchQ",
                                "stepBatchW",
                            ):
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

    def test_tiled_em_handles_readonly_storage_and_both_tile_tails(self):
        for kind in ("packed", "decoded", "likelihood"):
            with self.subTest(kind=kind):
                with tempfile.TemporaryDirectory() as dr:
                    tmp_path = Path(dr)
                    G, P, Q, _ = makeEmFixture(kind, 259, 16417, 16)
                    data = G if kind == "decoded" else G["data"]
                    np.save(tmp_path / "data.npy", data)
                    mapped = np.load(tmp_path / "data.npy", mmap_mode="r")
                    if kind == "decoded":
                        X = mapped
                    else:
                        X = {**G, "data": mapped, "mapped": True}
                        X = kernels.foldView(X, 1, 3, 1881)
                    results = []
                    for threshold in (10**9, 0):
                        p, t = P.copy(), np.zeros_like(Q)
                        with patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold):
                            kernels.accelP(X, P, p, Q, t)
                        results.append((p, t))
                    np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-12, rtol=2e-13)
                    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-10, rtol=2e-13)

    def test_likelihood_fold_counts_include_flat_entries_only_with_training_support(self):
        M, N, folds, seed = 41, 19, 3, 1881
        L = np.full((M, N, 3), np.float32(1 / 3), dtype=np.float32)
        L[0, ::3] = (0.8, 0.1, 0.1)
        L[-1, 1::3] = (0.8, 0.1, 0.1)
        observed = np.zeros((M, N), dtype=np.uint8)
        informative = np.any(L != np.float32(1 / 3), axis=2)
        for fold in range(folds):
            masked, _ = kernels.maskFold(observed, fold, folds, seed)
            training = masked != 9
            expected = 2.0 * training.sum(axis=0)
            expected[~np.any(informative & training, axis=0)] = 0.0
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

    def test_blas_q_tiles_match_sample_scans_with_masks_and_tails(self):
        for K in (2, 3, 4, 7, 16, 17):
            with self.subTest(K=K):
                with tempfile.TemporaryDirectory() as dr:
                    tmp_path = Path(dr)
                    N = 137 if K < 8 else 1021
                    G, P, Q, _ = makeEmFixture("packed", 1031, N, K)
                    np.save(tmp_path / "genotypes.npy", G["data"])
                    G["data"] = np.load(tmp_path / "genotypes.npy", mmap_mode="r")
                    G["mapped"] = True
                    for masked in (False, True):
                        X = kernels.foldView(G, 1, 3, 1881) if masked else G
                        expected = np.empty_like(Q)
                        actual = np.empty_like(Q)
                        T = functions.sqpState(P, Q, fixed=True)
                        S = functions.sqpState(P, Q, fixed=True)
                        nativeSqpMap(X, P, Q, None, expected, T)
                        functions.sqpMap(X, P, Q, None, actual, S)
                        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=1e-7)

    def test_likelihood_q_tiles_match_sample_scans_with_masks_and_tails(self):
        with tempfile.TemporaryDirectory() as dr:
            tmp_path = Path(dr)
            G, P, Q, _ = makeEmFixture("likelihood", 1031, 1021, 16)
            np.save(tmp_path / "likelihoods.npy", G["data"])
            L = np.load(tmp_path / "likelihoods.npy", mmap_mode="r")
            S = functions.sqpState(P, Q, fixed=True)
            expected, actual = np.empty_like(Q), np.empty_like(Q)
            H = np.empty((Q.shape[0], Q.shape[1], Q.shape[1]))
            grad = np.empty_like(Q)
            sqp.updateLikelihoodQ(L, Q, expected, P, H, grad, S["B"], 0.02, 0, 0, 1, 3, 1881)
            blasLikelihoodQ(L, Q, actual, P, S["hq"], S["gq"], S["B"], 0.02, 0, 0, 1, 3, 1881)
            np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=1e-12)


### Compare the production BLAS path with independent native statistics
class BlasTest(unittest.TestCase):
    def test_all_components_and_panel_sizes_use_blas(self):
        for k in (2, 3, 4, 5, 6, 7, 8, 16, 128):
            for n in (1, 33, 63, 64, 137, 256):
                for fixed in (False, True):
                    with self.subTest(K=k, N=n, fixed=fixed):
                        p, q = np.empty((19, k)), np.empty((n, k))
                        S = functions.sqpState(p, q, fixed=fixed)
                        self.assertIsNotNone(S["blas"])
                        self.assertEqual(S["hp"] is None, fixed)
                        self.assertLessEqual(S["blas"][1].nbytes, defaults.SQP_BLAS_WORKSPACE_BYTES)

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
        for k, m, n in ((1, 19, 23), (129, 19, 23), (8, -1, 23), (8, 19, 0)):
            with self.assertRaises(ValueError):
                sqp.blasWorkspace(k, m, n)

    def test_statistics_match_native_shards_masks_and_tile_tails(self):
        for k in (2, 3, 4, 5, 6, 7, 8, 17, 32, 128):
            for kind in ("decoded", "packed", "likelihood"):
                G, P, Q, _ = makeEmFixture(kind, 259, 269, k)
                for masked in (False, True):
                    X = kernels.maskFold(G, 1, 3, 1881)[0] if masked else G
                    data = X if kind == "decoded" else X["data"]
                    data.flags.writeable = False
                    f, n, s = kernels._mask(X)
                    gl, pack = kernels.isLikelihood(X), kernels.isPacked(X)
                    g = np.empty((0, 0), np.uint8) if gl else data
                    lks = data if gl else np.empty((0, 0, 3), np.float32)
                    pool, work = sqp.blasWorkspace(k, 259, 269)
                    basis = functions.simplexBasis(k)
                    for side in ("q", "p"):
                        with self.subTest(K=k, kind=kind, masked=masked, side=side):
                            q = Q[3:264] if side == "q" else Q
                            p = P if side == "q" else P[5:254]
                            out = np.empty_like(q if side == "q" else p)
                            H = np.empty((out.shape[0], k, k))
                            grad = np.empty_like(out)
                            ref = out.copy(), H.copy(), grad.copy()
                            if side == "q":
                                if gl:
                                    sqp.updateLikelihoodQ(
                                        data,
                                        q,
                                        ref[0],
                                        p,
                                        ref[1],
                                        ref[2],
                                        basis,
                                        0.02,
                                        269,
                                        3,
                                        f,
                                        n,
                                        s,
                                    )
                                elif pack:
                                    sqp.updateQPackedFold(
                                        data, q, ref[0], p, ref[1], ref[2], basis, 269, 3, f, n, s
                                    )
                                else:
                                    sqp.updateQ(data, q, ref[0], p, ref[1], ref[2], basis, 3)
                            elif gl:
                                sqp.updateLikelihoodP(
                                    data[5:254], q, p, ref[0], ref[1], ref[2], 0.02, 5, f, n, s
                                )
                            elif pack:
                                sqp.updatePPackedFold(
                                    data[5:254], q, p, ref[0], ref[1], ref[2], 269, 5, f, n, s
                                )
                            else:
                                sqp.updateP(data[5:254], q, p, ref[0], ref[1], ref[2])
                            with pool.limit(limits=1, user_api="blas"):
                                sqp.updateBlas(
                                    g if side == "q" or gl else g[5:254],
                                    lks if side == "q" else lks[5:254],
                                    p,
                                    q,
                                    out,
                                    H,
                                    grad,
                                    basis,
                                    work,
                                    side == "q",
                                    pack,
                                    gl,
                                    269,
                                    n0=3 if side == "q" else 0,
                                    m0=0 if side == "q" else 5,
                                    fold=f,
                                    folds=n,
                                    seed=s,
                                )
                            np.testing.assert_allclose(H, ref[1], atol=2e-10, rtol=2e-12)
                            np.testing.assert_allclose(grad, ref[2], atol=2e-11, rtol=2e-12)
                            np.testing.assert_allclose(out, ref[0], atol=2e-10, rtol=2e-9)

    def test_maps_preserve_modes_with_readonly_storage_and_small_shards(self):
        for k in (2, 3, 4, 16):
            for kind in ("decoded", "packed", "likelihood"):
                for masked in (False, True):
                    with tempfile.TemporaryDirectory() as dr:
                        G, P, Q, _ = makeEmFixture(kind, 259, 269, k)
                        X = kernels.maskFold(G, 1, 3, 1881)[0] if masked else G
                        data = X if kind == "decoded" else X["data"]
                        np.save(Path(dr) / "data.npy", data)
                        data = np.load(Path(dr) / "data.npy", mmap_mode="r")
                        X = data if kind == "decoded" else {**X, "data": data, "mapped": True}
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
                            nativeSqpMap(X, P, Q, pr, qr, S, y)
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

    def test_packed_low_k_optimizer_matches_native_with_fold_masks(self):
        opts = {"iter": 3, "tole": 1e-9, "check": 1, "quiet": True, "m_chunk": 73, "n_chunk": 65}
        for k in range(2, 8):
            G, P, Q, _ = makeEmFixture("packed", 259, 269, k)
            count = np.empty(Q.shape[0])
            shared.countPackedRows(G["data"], count, Q.shape[0])
            for masked in (False, True):
                X, nr = kernels.maskFold(G, 1, 3, 1881) if masked else (G, count)
                results = []
                for fn in (nativeSqpMap, functions.sqpMap):
                    p, q = P.copy(), Q.copy()
                    with patch.object(functions, "sqpMap", side_effect=fn):
                        res = functions.sqpRun(X, p, q, nr, None, opts)
                    results.append((p, q, res))
                with self.subTest(K=k, masked=masked):
                    for i in (0, 1):
                        np.testing.assert_allclose(
                            results[0][i], results[1][i], atol=2e-9, rtol=2e-9
                        )
                    self.assertAlmostEqual(results[0][2]["like"], results[1][2]["like"], places=6)
                    self.assertEqual(results[0][2]["status"], results[1][2]["status"])
                    self.assertEqual(results[0][2]["iter"], results[1][2]["iter"])

    def test_nested_blas_preserves_workers_and_restores_limits(self):
        G, P, Q, _ = makeEmFixture("packed", 131, 137, 8)
        S = functions.sqpState(P, Q, fixed=True)
        pool = S["blas"][0]
        fn = sqp.updateBlas

        def scan(*args, **kwargs):
            info = pool.info()
            self.assertTrue(all(p["num_threads"] == 1 for p in info if p["user_api"] == "blas"))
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

    def test_boundary_and_empty_rows_preserve_native_updates(self):
        G, P, Q, _ = makeEmFixture("decoded", 131, 137, 8)
        P[:2] = 1e-5
        P[2:4] = 1 - 1e-5
        Q[:8] = np.eye(8)
        G[4] = 9
        G[:, 9] = 9
        for X in (G, packGenotypes(G)):
            maps = []
            for fn in (nativeSqpMap, functions.sqpMap):
                S = functions.sqpState(P, Q, 73, 65)
                p, q = np.empty_like(P), np.empty_like(Q)
                fn(X, P, Q, p, q, S)
                maps.append((p, q))
                np.testing.assert_array_equal(p[4], P[4])
            for a, b in zip(maps[0], maps[1], strict=True):
                # Extreme rows amplify reordered sums in the QP solve
                np.testing.assert_allclose(a, b, atol=1e-6, rtol=0)
            like = [kernels.loglikeMissing(X, p, q) for p, q in maps]
            tol = defaults.OPTIMIZER_TOLERANCE * np.count_nonzero(G != 9)
            self.assertLess(abs(like[0] - like[1]), tol)
            for p, q in maps:
                assertValid(p, q)


if __name__ == "__main__":
    unittest.main()
