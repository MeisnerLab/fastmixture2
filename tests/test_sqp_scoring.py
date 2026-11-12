"""Exact SQP scoring and reusable Q updates."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import _unpack, cpuSqp, foldMask, makeEmFixture, packGenotypes

from fastmixture2 import defaults, functions, kernels, sqp


### Include bounds, missing calls and difficult likelihood triplets
def fixture(kind, k=3):
    x, p, q, _ = makeEmFixture(kind, 73, 141, k)
    p[:4] = np.array([1e-5, 1.0 - 1e-5, 0.5, 0.5])[:, None]
    q[:k] = np.eye(k)
    if kind == "likelihood":
        x = x["data"]
        x[0] = [0.0, 0.0, 1.0]
        x[1] = [1e-44, 1.0, 1e-44]
        x[2] = np.float32(1 / 3)
        x[3] = [0.5, 0.0, 0.5]
        g = kernels.likelihoodData(x)
    else:
        x = _unpack(x)
        x[2] = 9
        x[:, 11] = 9
        g = packGenotypes(x)
    g["data"].flags.writeable = False
    return x, g, p, q


### Compute each input objective independently
def values(x, p, q):
    h = p @ q.T
    v = np.where(x > 0, h, 1.0 - h) * np.where(x > 1, h, 1.0 - h)
    return np.log(np.where(x == 9, 1.0, v))


### Apply one native Q shard with its global sample offset
def update(g, p, q, score, cols, fold=(-1, 1, 0)):
    data = g["data"]
    b = q[cols]
    out = np.empty_like(b)
    h = np.full((out.shape[0], q.shape[1], q.shape[1]), np.nan)
    grad = np.full_like(out, np.nan)
    pool, work = sqp.blasWorkspace(q.shape[1], p.shape[0], b.shape[0], score=score)
    with pool.limit(limits=1, user_api="blas"):
        ll = sqp.updateBlas(
            data,
            None,
            p,
            b,
            out,
            h,
            grad,
            functions.simplexBasis(q.shape[1]),
            work,
            True,
            False,
            q.shape[0],
            n0=cols.start,
            fold=fold[0],
            folds=fold[1],
            seed=fold[2],
            score=score,
        )
    return ll, out, h, grad


class SqpScoringTest(unittest.TestCase):
    def test_score_cache_borrows_p_statistics_and_is_consumed_before_overwrite(self):
        _, g, p, q = fixture("packed")
        for fixed, m in ((False, 73), (False, 11), (True, 73)):
            with self.subTest(fixed=fixed, m=m):
                a = p[:0] if fixed else p
                s = functions.sqpState(a, q, m, 17, fixed=fixed, score=True)
                ref = functions.sqpState(a, q, m, 17, fixed=fixed)
                self.assertEqual(np.shares_memory(s["q"], s["hp"]), not fixed and m == 73)
                pr, p1 = (None, None) if fixed else (np.empty_like(p), np.empty_like(p))
                qr, q1 = np.empty_like(q), np.empty_like(q)
                for _ in range(2):
                    ll = functions._sqpScore(g, p, q, s)
                    np.testing.assert_allclose(
                        ll, kernels.loglikeMissing(g, p, q), atol=2e-8, rtol=2e-13
                    )
                    self.assertFalse(np.shares_memory(s["q"], q1))
                    functions.sqpMap(g, p, q, pr, qr, ref)
                    with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as update:
                        functions.sqpMap(g, p, q, p1, q1, s)
                    self.assertFalse(any(c.args[9] for c in update.call_args_list))
                    self.assertNotIn("src", s)
                    np.testing.assert_allclose(q1, qr, atol=2e-10, rtol=2e-12)
                    if not fixed:
                        np.testing.assert_allclose(p1, pr, atol=2e-10, rtol=2e-12)
                        p, p1 = p1, p
                    q, q1 = q1, q

    def test_run_bounds_the_score_cache_separately_from_tile_scratch(self):
        x, _, p, q = fixture("packed")
        x[0, 11] = 1
        g = packGenotypes(x)
        nrm = 2.0 * (x != 9).sum(axis=0)
        state = functions.sqpState
        full = defaults.SQP_MARKER_WORKSPACE_BYTES
        for limit in (q.nbytes - 1, q.nbytes, full):
            calls = []

            def allocate(*args, **kw):
                calls.append(kw["score"])
                with patch.object(defaults, "SQP_MARKER_WORKSPACE_BYTES", full):
                    return state(*args, **kw)

            with (
                self.subTest(limit=limit),
                patch.object(defaults, "SQP_BLAS_WORKSPACE_BYTES", 64),
                patch.object(defaults, "SQP_MARKER_WORKSPACE_BYTES", limit),
                patch.object(functions, "sqpState", side_effect=allocate),
            ):
                run = dict(iter=1, tole=1e-10, check=1, quiet=True)
                result = functions.sqpRun(g, p.copy(), q.copy(), nrm, None, run)
            self.assertEqual(calls, [q.nbytes <= limit])
            self.assertTrue(np.isfinite(result["like"]))

    def test_scoring_preserves_statistics_and_matches_exact_objective(self):
        cols = slice(3, 135)
        for k in (3, 8):
            x, g, p, q = fixture("packed", k)
            for fold in ((-1, 1, 0), (1, 3, 1881)):
                mask = foldMask(x.shape[:2], *fold)
                with self.subTest(K=k, fold=fold[0]):
                    ref = update(g, p, q, False, cols, fold)
                    got = update(g, p, q, True, cols, fold)
                    self.assertIsNone(ref[0])
                    for a, b in zip(got[1:], ref[1:]):
                        np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-12)
                    v = values(x[:, cols], p, q[cols])
                    expected = np.where(mask[:, cols], 0.0, v).sum()
                    np.testing.assert_allclose(got[0], expected, atol=2e-8, rtol=2e-13)

    def test_scored_workspaces_remain_bounded(self):
        for fixed in (False, True):
            _, a = sqp.blasWorkspace(8, 73, 141, fixed, 1 << 20)
            _, b = sqp.blasWorkspace(8, 73, 141, fixed, 1 << 20, score=True)
            self.assertGreaterEqual(b.shape[1], a.shape[1])
            if fixed:
                self.assertGreater(b.shape[1], a.shape[1])
            else:
                self.assertEqual(b.shape[1], a.shape[1])
            self.assertLessEqual(b.nbytes, 1 << 20)
        with self.assertRaises(ValueError):
            sqp.blasWorkspace(8, 73, 141, limit=1, score=True)

    def test_cached_q_update_survives_buffer_rotations_and_is_consumed_once(self):
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                _, g, p, q = fixture("packed")
                s = functions.sqpState(p[:0] if fixed else p, q, 11, 17, fixed=fixed, score=True)
                ref = functions.sqpState(p[:0] if fixed else p, q, 11, 17, fixed=fixed)
                p1, pr = (None, None) if fixed else (np.empty_like(p), np.empty_like(p))
                q1, qr = np.empty_like(q), np.empty_like(q)
                for _ in range(2):
                    ll = functions._sqpScore(g, p, q, s)
                    np.testing.assert_allclose(
                        ll, kernels.loglikeMissing(g, p, q), atol=2e-8, rtol=2e-13
                    )
                    self.assertIs(s["src"][0], g)
                    self.assertIs(s["src"][1], p)
                    self.assertIs(s["src"][2], q)
                    self.assertEqual(s["src"][3], kernels._mask(g))
                    functions.sqpMap(g, p, q, pr, qr, ref)
                    with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as call:
                        functions.sqpMap(g, p, q, p1, q1, s)
                    self.assertFalse(any(c.args[9] for c in call.call_args_list))
                    self.assertNotIn("src", s)
                    np.testing.assert_allclose(q1, qr, atol=2e-10, rtol=2e-12)
                    if not fixed:
                        np.testing.assert_allclose(p1, pr, atol=2e-10, rtol=2e-12)
                        p, p1 = p1, p
                    q, q1 = q1, q
                with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as call:
                    functions.sqpMap(g, p, q, p1, q1, s)
                self.assertTrue(any(c.args[9] for c in call.call_args_list))

    def test_equal_values_in_different_buffers_do_not_reuse_cached_q(self):
        _, g, p, q = fixture("packed")
        for which in ("p", "q"):
            with self.subTest(which=which):
                s = functions.sqpState(p, q, 11, 17, score=True)
                functions._sqpScore(g, p, q, s)
                s["q"].fill(np.nan)
                a, b = (p.copy(), q) if which == "p" else (p, q.copy())
                out = np.empty_like(q)
                with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as call:
                    functions.sqpMap(g, a, b, None, out, s)
                self.assertTrue(any(c.args[9] for c in call.call_args_list))
                self.assertTrue(np.isfinite(out).all())
                self.assertNotIn("src", s)

    def test_changed_data_or_fold_invalidates_cached_q(self):
        _, g, p, q = fixture("packed")
        for change in ("data", "view", "fold"):
            with self.subTest(change=change):
                x = kernels.foldView(g, 0, 3, 1881) if change == "fold" else g
                s = functions.sqpState(p, q, 11, 17, score=True)
                functions._sqpScore(x, p, q, s)
                s["q"].fill(np.nan)
                if change == "data":
                    data = g["data"].copy()
                    data[8, 0] ^= 3
                    x = kernels.packedGenotypes(data, q.shape[0])
                elif change == "view":
                    x = kernels.foldView(g, 1, 3, 1881)
                else:
                    x["fold"] = 1
                out, ref = np.empty_like(q), np.empty_like(q)
                functions.sqpMap(x, p, q, None, ref, functions.sqpState(p, q, 11, 17))
                with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as call:
                    functions.sqpMap(x, p, q, None, out, s)
                self.assertTrue(any(c.args[9] for c in call.call_args_list))
                np.testing.assert_allclose(out, ref, atol=2e-10, rtol=2e-12)
                self.assertNotIn("src", s)

    def test_weights_or_labels_invalidate_cached_q(self):
        _, g, p, q = fixture("packed")
        for change in ("weights", "labels"):
            with self.subTest(change=change):
                s = functions.sqpState(p, q, 11, 17, score=True)
                functions._sqpScore(g, p, q, s)
                s["q"].fill(np.nan)
                if change == "weights":
                    args = {
                        "markers": np.array([0, 3, 7, 11, 31, 68], np.uint32),
                        "weights": np.array([1, 2, 3, 0, 2, 4], np.uint32),
                    }
                else:
                    y = np.zeros(q.shape[0], np.uint8)
                    y[:17] = 1
                    args = {"y": y}
                out, ref = np.empty_like(q), np.empty_like(q)
                functions.sqpMap(g, p, q, None, ref, functions.sqpState(p, q, 11, 17), **args)
                with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as call:
                    functions.sqpMap(g, p, q, None, out, s, **args)
                self.assertTrue(any(c.args[9] for c in call.call_args_list))
                np.testing.assert_allclose(out, ref, atol=2e-10, rtol=2e-12)
                self.assertNotIn("src", s)

    def test_scoring_rejects_unsupported_modes(self):
        _, g, p, q = fixture("packed")
        y = np.zeros(q.shape[0], np.uint8)
        y[:17] = 1
        s = functions.sqpState(p, q, 11, 17, score=True)
        _, gl, _, _ = fixture("likelihood")
        u = np.array([0, 3], np.uint32)
        for x, args in ((gl, {}), (g, {"y": y}), (g, {"markers": u}), (g, {"weights": u})):
            with self.subTest(mode=tuple(args) if args else "likelihood"):
                with self.assertRaisesRegex(ValueError, "unweighted genotypes"):
                    functions.sqpMap(x, p, q, None, np.empty_like(q), s, score=True, **args)

        for gl, q_side, kw in (
            (True, True, {}),
            (False, False, {}),
            (False, True, {"markers": u, "weights": u}),
        ):
            x = np.ones((73, 141, 3), np.float32) if gl else g["data"]
            out = np.empty_like(q if q_side else p)
            h, grad = np.empty((out.shape[0], 3, 3)), np.empty_like(out)
            with self.subTest(gl=gl, q_side=q_side, weights=bool(kw)):
                with self.assertRaisesRegex(ValueError, "unweighted genotype Q"):
                    cpuSqp(x, p, q, out, h, grad, q_side, gl, score=True, **kw)

    def test_unpaired_weights_cannot_bypass_validation_with_cached_q(self):
        _, g, p, q = fixture("packed")
        s = functions.sqpState(p, q, 11, 17, score=True)
        functions._sqpScore(g, p, q, s)
        with self.assertRaisesRegex(ValueError, "paired"):
            functions.sqpMap(g, p, q, None, np.empty_like(q), s, weights=np.ones(2, np.uint32))
        self.assertNotIn("src", s)

    def test_supervised_runs_use_the_unscored_path(self):
        state = functions.sqpState
        for kind in ("packed", "likelihood"):
            x, g, p, q = fixture(kind)
            if kind == "packed":
                x[0, 11] = 1
                g = packGenotypes(x)
            y = np.zeros(q.shape[0], np.uint8)
            y[:17] = 1
            kernels.superQ(q, y)
            expected = q[y > 0].copy()
            nr = np.full(q.shape[0], 2.0 * p.shape[0])
            if kind == "packed":
                nr = 2.0 * (x != 9).sum(axis=0)
            fn = functions.likelihoodRun if kind == "likelihood" else functions.sqpRun
            run = {"iter": 1, "tole": 0.0, "check": 10, "quiet": True, "n_chunk": 17}
            with (
                self.subTest(kind=kind),
                patch.object(functions, "sqpState", wraps=state) as alloc,
                patch.object(
                    functions, "_sqpScore", side_effect=AssertionError("supervised score")
                ),
            ):
                result = fn(g, p, q, nr, y, run)
            self.assertFalse(alloc.call_args.kwargs.get("score", False))
            self.assertTrue(np.isfinite(result["like"]))
            np.testing.assert_array_equal(q[y > 0], expected)

    def test_backtracking_reuses_the_exact_first_map(self):
        for mode in ("joint", "fixed", "supervised"):
            with self.subTest(mode=mode):
                _, g, p, q = fixture("likelihood")
                fixed = mode == "fixed"
                y = None
                if mode == "supervised":
                    y = np.zeros(q.shape[0], np.uint8)
                    y[:17] = 1
                    kernels.superQ(q, y)
                s = functions.sqpState(p, q, 11, 17, fixed=fixed)
                s["base"] = None if fixed else np.empty_like(p), np.empty_like(q)
                z = functions.zalState(p[:0] if fixed else p, q)
                p1, p2, pr = (
                    (None, None, None) if fixed else tuple(np.empty_like(p) for _ in range(3))
                )
                q1, q2, qr = (np.empty_like(q) for _ in range(3))
                functions.sqpMap(g, p, q, pr, qr, s, y)
                functions.sqpZal(g, p, q, p1, p2, q1, q2, s, z, y)
                with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as call:
                    ll, first = functions._likelihoodBacktrack(
                        g, p, q, p1, p2, q1, q2, s, kernels.loglike, float("-inf"), y, fixed
                    )
                call.assert_not_called()
                self.assertTrue(first)
                self.assertTrue(np.isfinite(ll))
                np.testing.assert_array_equal(q1, qr)
                if not fixed:
                    np.testing.assert_array_equal(p1, pr)
                self.assertNotIn("base_src", s)

    def test_first_map_cache_is_invalidated_by_fold_changes(self):
        _, g, p, q = fixture("likelihood")
        g = kernels.foldView(g, 0, 3, 181)
        s = functions.sqpState(p, q, 11, 17)
        s["base"] = np.empty_like(p), np.empty_like(q)
        p1, p2, pr = (np.empty_like(p) for _ in range(3))
        q1, q2, qr = (np.empty_like(q) for _ in range(3))
        functions.sqpZal(g, p, q, p1, p2, q1, q2, s, functions.zalState(p, q))
        g["fold"] = 1
        for a in s["base"]:
            a.fill(np.nan)
        functions.sqpMap(g, p, q, pr, qr, functions.sqpState(p, q, 11, 17))
        with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as call:
            functions._likelihoodBacktrack(
                g, p, q, p1, p2, q1, q2, s, kernels.loglike, float("-inf"), None, False
            )
        self.assertTrue(call.called)
        np.testing.assert_array_equal(p1, pr)
        np.testing.assert_array_equal(q1, qr)


if __name__ == "__main__":
    unittest.main()
