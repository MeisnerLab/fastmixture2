"""Regression tests for optimizers, SQP scoring, and simplex boundary constraints."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import (
    _unpack,
    assertValid,
    cpuSqp,
    cudaSession,
    foldMask,
    makeEmFixture,
    makeFixture,
    packGenotypes,
    referenceEmMap,
)

from fastmixture2 import defaults, functions, gpu, kernels, shared, sqp, svd, utils

M, N, K, D, P, Q, _ = makeFixture()
G = packGenotypes(D)


### Build one scoring fixture with bounds, missing calls, and difficult triplets
def scoringFixture(kind, k=3):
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


### Apply one native Q shard with its global sample offset
def scoredUpdate(g, p, q, score, cols, fold=(-1, 1, 0)):
    b = q[cols]
    out = np.empty_like(b)
    h = np.full((out.shape[0], q.shape[1], q.shape[1]), np.nan)
    grad = np.full_like(out, np.nan)
    pool, work = sqp.blasWorkspace(q.shape[1], p.shape[0], b.shape[0], score=score)
    with pool.limit(limits=1, user_api="blas"):
        ll = sqp.updateBlas(
            g["data"],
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


### Exercise zero, negative, overflowing, and pure-ancestry rows
def boundaryRows(k):
    return np.vstack((np.zeros(k), -np.ones(k), np.linspace(-2, 3, k), np.eye(k)))


### Independently constrain simplex rows in NumPy
def normalizeRows(q):
    q = np.clip(q, 1e-5, 1.0 - 1e-5)
    return q / q.sum(axis=1, keepdims=True)


### Create pure rows with strongly curved, inward likelihood directions
def curvedFixture():
    rng = np.random.default_rng(0)
    p = np.clip(rng.beta(0.2, 0.2, (32, 3)), 1e-5, 1 - 1e-5)
    q = np.eye(3)
    g = rng.binomial(2, p @ (0.5 * q + 0.5 * np.roll(q, 1, axis=1)).T).astype(np.uint8)
    return g, p, q


### Keep full-rank curvature despite nearly identical reference populations
def rankFixture():
    rng = np.random.default_rng(0)
    p = np.clip(rng.beta(0.2, 0.2, (256, 5)), 1e-5, 1 - 1e-5)
    p[:, 4] = np.clip(p[:, 1] + rng.normal(0, 0.001, 256), 1e-5, 1 - 1e-5)
    q = np.array([[0.0, 0.4, 0.0, 0.0, 0.6]])
    g = rng.binomial(2, p @ np.full((5, 1), 0.2)).astype(np.uint8)
    return g, p, q


### Solve each small Q quadratic independently by enumerating simplex faces
def referenceQStep(g, p, q):
    out = np.empty_like(q)
    k = q.shape[1]
    for i, x in enumerate(q):
        f = p @ x
        d = g[:, i]
        a = p.T @ (d / f - (2 - d) / (1 - f))
        h = p.T @ ((d / f**2 + (2 - d) / (1 - f) ** 2)[:, None] * p)
        best = np.inf
        for mask in range(1, 1 << k):
            ix = np.array([j for j in range(k) if mask & (1 << j)])
            n = ix.size
            mat = np.ones((n + 1, n + 1))
            mat[:n, :n], mat[-1, -1] = h[np.ix_(ix, ix)], 0.0
            y = np.zeros(k)
            y[ix] = np.linalg.solve(mat, np.r_[(h @ x + a)[ix], 1.0])[:n]
            v = y - x
            score = 0.5 * v @ h @ v - a @ v
            if np.all(y >= 0) and score < best:
                best, out[i] = score, y
    return normalizeRows(out)


### Check CPU optimizers, sharding, fallbacks, and ZAL acceleration
class OptimizersTest(unittest.TestCase):
    def test_simplex_basis_is_symmetric_and_orthogonal(self):
        for k in (2, 3, 5, 16, defaults.K_MAX):
            B = functions.simplexBasis(k)
            self.assertTrue(B.flags.c_contiguous)
            np.testing.assert_allclose(B, B.T, atol=2e-15, rtol=0)
            np.testing.assert_allclose(B.T @ B, np.eye(k), atol=1e-14, rtol=0)
            np.testing.assert_allclose(B[:, 0], -1.0 / np.sqrt(k), atol=2e-15, rtol=0)

    def test_called_cpu_dispatches_directly_to_sqp(self):
        p, q = P.copy(), Q.copy()
        q_nrm = np.full(N, 2.0 * M)
        expected = {"like": -123.0, "iter": 2, "conv": True}
        run = {"iter": 2, "tole": 1e-9, "check": 5}
        with (
            patch.object(
                functions, "quasi", side_effect=AssertionError("CPU path entered warm phase")
            ) as warm,
            patch.object(functions, "sqpRun", return_value=expected) as mocked,
        ):
            res = functions.hybridRun(G, p, q, q_nrm, None, run)
        self.assertIs(res, expected)
        warm.assert_not_called()
        mocked.assert_called_once()
        self.assertIs(mocked.call_args.kwargs["L0"], None)

    def test_packed_rescue_qn_matches_dense_em_reference(self):
        p1, q1 = referenceEmMap(D, P, Q)
        p2, q2 = referenceEmMap(D, p1, q1)
        ref = [P.copy(), Q.copy(), np.zeros_like(Q), p1, p2, q1, q2]
        kernels.jumpP(ref[0], ref[3], ref[4])
        kernels.jumpQ(ref[1], ref[5], ref[6])
        out = [
            P.copy(),
            Q.copy(),
            np.zeros_like(Q),
            np.empty_like(P),
            np.empty_like(P),
            np.empty_like(Q),
            np.empty_like(Q),
        ]
        functions.quasi(G, *out)
        for x, y in zip(out, ref, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-12)

        q_proj = Q.copy()
        functions.quasi(
            G,
            P.copy(),
            q_proj,
            np.zeros_like(q_proj),
            None,
            None,
            np.empty_like(q_proj),
            np.empty_like(q_proj),
        )
        np.testing.assert_allclose(q_proj.sum(axis=1), 1.0, atol=1e-12, rtol=0)

    def test_sharded_and_chunked_sqp_match_single_workspace(self):
        p_full, q_full = np.empty_like(P), np.empty_like(Q)
        functions.sqpMap(G, P, Q, p_full, q_full, functions.sqpState(P, Q, M, N))
        assertValid(p_full, q_full)
        self.assertGreaterEqual(kernels.loglike(G, p_full, q_full), kernels.loglike(G, P, Q))

        p_chunk, q_chunk = np.empty_like(P), np.empty_like(Q)
        functions.sqpMap(G, P, Q, p_chunk, q_chunk, functions.sqpState(P, Q, 47, 11))
        np.testing.assert_allclose(p_chunk, p_full, atol=1e-12, rtol=0)
        np.testing.assert_allclose(q_chunk, q_full, atol=1e-12, rtol=0)

        with patch.object(defaults, "SQP_SAMPLE_WORKSPACE_BYTES", 11 * (K * K + K) * 8):
            sharded = functions.sqpState(P, Q, M, N)
        self.assertEqual(sharded["n"], 11)
        p_auto, q_auto = np.empty_like(P), np.empty_like(Q)
        functions.sqpMap(G, P, Q, p_auto, q_auto, sharded)
        np.testing.assert_allclose(p_auto, p_full, atol=1e-12, rtol=0)
        np.testing.assert_allclose(q_auto, q_full, atol=1e-12, rtol=0)

        geno = D.copy()
        geno[::13, ::7] = 9
        packed = packGenotypes(geno)
        p1, q1, p2, q2 = (np.empty_like(P), np.empty_like(Q), np.empty_like(P), np.empty_like(Q))
        functions.sqpMap(packed, P, Q, p1, q1, functions.sqpState(P, Q, 47, 11))
        functions.sqpMap(packed, P, Q, p2, q2, functions.sqpState(P, Q, 47, 7))
        np.testing.assert_allclose(p2, p1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(q2, q1, atol=1e-12, rtol=0)

    def test_sqp_stack_capacity_matches_public_limit(self):
        k = defaults.K_MAX
        self.assertEqual(sqp.COMPILED_MAX_COMPONENTS, k)
        geno = np.array([[0], [2]], dtype=np.uint8)
        p = np.full((2, k), 0.5)
        q = np.full((1, k), 1.0 / k)
        q_next = np.empty_like(q)
        state = functions.sqpState(p, q, 2, 1)
        cpuSqp(
            packGenotypes(geno)["data"],
            p,
            q,
            q_next,
            state["hq"],
            state["gq"],
            q_side=True,
            B=state["B"],
            samples=1,
        )
        self.assertTrue(np.all(np.isfinite(q_next)))
        np.testing.assert_allclose(q_next.sum(axis=1), 1.0, atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            functions.sqpState(np.full((2, k + 1), 0.5), np.full((1, k + 1), 1.0 / (k + 1)), 2, 1)

    def test_sqp_and_hybrid_runs_are_monotone_across_modes_and_shards(self):
        before = kernels.loglike(G, P, Q)
        for runner in (functions.sqpRun, functions.hybridRun):
            p, q = P.copy(), Q.copy()
            res = runner(
                G,
                p,
                q,
                np.full(N, 2.0 * M),
                None,
                {"iter": 3, "tole": 0.0, "check": 10, "m_chunk": 64, "n_chunk": 13},
            )
            self.assertGreaterEqual(res["like"], before)
            assertValid(p, q)

        missing = D.copy()
        missing[::17, ::9] = 9
        q_nrm = 2.0 * np.sum(missing != 9, axis=0)
        geno = packGenotypes(missing)
        res_q, scores = [], []
        for chunk in (13, N):
            p, q = P.copy(), Q.copy()
            p_ref = p.copy()
            b0 = kernels.loglikeMissing(geno, p, q)
            out = functions.hybridRun(
                geno,
                p,
                q,
                q_nrm,
                None,
                {"iter": 4, "tole": 0.0, "check": 10, "n_chunk": chunk},
                fixed=True,
            )
            np.testing.assert_array_equal(p, p_ref)
            self.assertGreaterEqual(out["like"], b0)
            np.testing.assert_almost_equal(
                out["like"], kernels.loglikeMissing(geno, p, q), decimal=9
            )
            assertValid(p, q)
            res_q.append(q)
            scores.append(out["like"])
        # Allow objective roundoff and its square-root scale in Q near convergence
        eps = np.finfo(np.float64).eps
        np.testing.assert_allclose(scores[0], scores[1], atol=64 * eps * abs(scores[0]), rtol=0)
        np.testing.assert_allclose(res_q[0], res_q[1], atol=8 * np.sqrt(eps), rtol=0)

    def test_cpu_optimizer_validates_parameter_boundaries(self):
        run = {"iter": 1, "tole": 0.0, "check": 10, "quiet": True}
        q_nrm = np.full(N, 2.0 * M)
        bad_q = Q.copy()
        bad_q[0, 0] += 0.1
        for p, q, nrm, y in (
            (P[:-1].copy(), Q.copy(), q_nrm, None),
            (P.copy(), Q.astype(np.float32), q_nrm, None),
            (P.copy(), bad_q, q_nrm, None),
            (P.copy(), Q.copy(), q_nrm[:-1], None),
            (P.copy(), Q.copy(), q_nrm, np.zeros(N, dtype=np.int64)),
        ):
            with self.assertRaises(ValueError):
                functions.sqpRun(G, p, q, nrm, y, run)

    def test_sqp_stalls_and_nonfinite_proposals_use_safe_fallbacks(self):
        geno = np.array(
            [
                [9, 2, 9, 0, 9, 9, 1, 9],
                [9, 0, 0, 1, 0, 0, 2, 1],
                [2, 1, 1, 1, 9, 2, 0, 2],
                [0, 1, 1, 1, 9, 0, 0, 9],
                [1, 0, 0, 1, 0, 9, 0, 9],
            ],
            dtype=np.uint8,
        )
        p_s = np.array(
            [
                [0.3886746589594906, 0.6704513453532449],
                [0.5372291694905960, 0.21224210330498383],
                [0.7357506862806157, 0.6434811326395707],
                [0.7764245858531843, 0.13432479956847557],
                [0.6241511785339199, 0.2777060458363817],
            ]
        )
        q_s = np.array(
            [
                [0.1592215285, 0.8407784715],
                [0.0772183626, 0.9227816374],
                [0.1416670283, 0.8583329717],
                [0.4719536609, 0.5280463391],
                [0.0246372920, 0.9753627080],
                [0.3639830131, 0.6360169869],
                [0.4969342691, 0.5030657309],
                [0.1138774428, 0.8861225572],
            ]
        )
        packed = packGenotypes(geno)
        before = kernels.loglikeMissing(packed, p_s, q_s)
        res = functions.sqpRun(
            packed,
            p_s,
            q_s,
            2.0 * np.sum(geno != 9, axis=0),
            None,
            {"iter": 1, "tole": 0.0, "check": 10, "quiet": True},
            L0=before,
        )
        self.assertGreaterEqual(res["like"], before + 1.0)
        np.testing.assert_almost_equal(
            res["like"], kernels.loglikeMissing(packed, p_s, q_s), decimal=10
        )
        assertValid(p_s, q_s)

        for mode in ("projection", "supervised"):
            with self.subTest(mode=mode):
                p, q = P.copy(), Q.copy()
                p_ref = p.copy()
                y = None
                if mode == "supervised":
                    y = np.zeros(N, dtype=np.uint8)
                    y[:6] = np.resize(np.arange(1, K + 1, dtype=np.uint8), 6)
                    kernels.superQ(q, y)
                    expected = q[y > 0].copy()
                b0 = kernels.loglike(G, p, q)

                def stalled(_g, p0, q0, p1, _p2, q1, _q2, *_args, **_kwargs):
                    if p1 is not None:
                        p1[:] = p0
                    q1[:] = q0
                    return b0, True

                with patch.object(functions, "_sqpCandidate", side_effect=stalled):
                    res = functions.sqpRun(
                        G,
                        p,
                        q,
                        np.full(N, 2.0 * M),
                        y,
                        {"iter": 1, "tole": 0.0, "check": 10, "quiet": True},
                        L0=b0,
                        fixed=mode == "projection",
                    )
                if mode == "projection":
                    np.testing.assert_array_equal(p, p_ref)
                else:
                    np.testing.assert_array_equal(q[y > 0], expected)
                self.assertGreaterEqual(res["like"], b0)
                np.testing.assert_almost_equal(res["like"], kernels.loglike(G, p, q), decimal=10)

        p, q = P.copy(), Q.copy()
        q_ref = q.copy()

        def nonfinite(_g, _p, _q, _p1, _p2, q1, q2, *_args):
            q1.fill(np.nan)
            q2.fill(1.0 / q2.shape[1])
            return True

        with (
            patch.object(functions, "sqpZal", nonfinite),
            patch.object(functions.kernels, "loglike", side_effect=(np.nan, 9.0)),
            patch.object(functions, "_emCandidate", return_value=(9.0, False)),
        ):
            res = functions.sqpRun(
                G,
                p,
                q,
                np.full(N, 2.0 * M),
                None,
                {"iter": 2, "tole": 0.0, "check": 10},
                L0=10.0,
                fixed=True,
            )
        self.assertEqual(
            (res["like"], res["status"], res["conv"]), (10.0, "stalled optimization", False)
        )
        np.testing.assert_array_equal(q, q_ref)

    def test_sqp_zal_proposal_preserves_state_and_roundoff_fallback(self):
        p, q = P.copy(), Q.copy()
        p_ref, q_ref = p.copy(), q.copy()
        p1, p2, q1, q2 = np.empty_like(p), np.empty_like(p), np.empty_like(q), np.empty_like(q)
        S = functions.sqpState(p, q, 64, 13)
        Z = functions.zalState(p, q)
        self.assertTrue(functions.sqpZal(G, p, q, p1, p2, q1, q2, S, Z))
        np.testing.assert_array_equal(p, p_ref)
        np.testing.assert_array_equal(q, q_ref)
        assertValid(p1, q1)

        L = -100.0
        score = MagicMock(side_effect=(np.nextafter(L, np.inf), L + 1.0))
        with patch.object(functions, "sqpZal", return_value=True):
            val, first = functions._sqpCandidate(G, p, q, p1, p2, q1, q2, S, Z, score, L)
        self.assertFalse(first)
        self.assertEqual(val, L + 1.0)

    def test_zal_float32_history_secants_products_and_correction_match_reference(self):
        state = functions.zalState(P, Q, depth=3)
        for name in ("up", "vp", "uq", "vq"):
            self.assertEqual(state[name].dtype, np.float32)

        rng = np.random.default_rng(53)
        for n, k in ((0, 3), (17, 3), (4097, 16)):
            with self.subTest(rows=n, K=k):
                x = rng.random((n, k))
                x1 = x + rng.normal(0.0, 1e-10, x.shape)
                x2 = x1 + rng.normal(0.0, 1e-10, x.shape)
                for a in (x, x1, x2):
                    a.flags.writeable = False
                u, v = np.empty(x.shape, np.float32), np.empty(x.shape, np.float32)
                kernels.zalInsert(x, x1, x2, u, v)
                np.testing.assert_array_equal(u, (x1 - x).astype(np.float32))
                np.testing.assert_array_equal(v, (x2 - x1).astype(np.float32))

        rng = np.random.default_rng(57)
        up = rng.normal(size=(3, 41)).astype(np.float32)
        vp = rng.normal(size=up.shape).astype(np.float32)
        uq = rng.normal(size=(3, 17)).astype(np.float32)
        vq = rng.normal(size=uq.shape).astype(np.float32)
        A, b = functions._zalProducts(up, vp, uq, vq, 2)
        expected_a, expected_b = np.zeros((3, 3)), np.zeros(3)
        for u, v in ((up, vp), (uq, vq)):
            u64 = u.astype(float)
            expected_a += u64 @ (u - v).astype(float).T
            expected_b -= u64 @ u[2].astype(float)
        np.testing.assert_allclose(A, expected_a, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(b, expected_b, atol=1e-12, rtol=1e-12)

        rng = np.random.default_rng(59)
        x = rng.random((23, K))
        v = rng.normal(0.0, 0.02, (3, *x.shape)).astype(np.float32)
        a = rng.normal(0.0, 0.5, 3)
        expected = np.clip(
            x - np.einsum("i,ijk->jk", a.astype(np.float32), v, optimize=False), 1e-5, 1.0 - 1e-5
        )
        functions._zalCorrect(x, v, a)
        np.testing.assert_allclose(x, expected, atol=1e-9, rtol=0.0)


### Check exact SQP scoring and reusable Q caches
class SqpScoringTest(unittest.TestCase):
    def test_scoring_preserves_statistics_and_matches_exact_objective(self):
        cols = slice(3, 135)
        for k in (3, 8):
            x, g, p, q = scoringFixture("packed", k)
            for fold in ((-1, 1, 0), (1, 3, 1881)):
                mask = foldMask(x.shape[:2], *fold)
                with self.subTest(K=k, fold=fold[0]):
                    ref = scoredUpdate(g, p, q, False, cols, fold)
                    got = scoredUpdate(g, p, q, True, cols, fold)
                    self.assertIsNone(ref[0])
                    for a, b in zip(got[1:], ref[1:]):
                        np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-12)
                    h = p @ q[cols].T
                    sub = x[:, cols]
                    v = np.log(
                        np.where(
                            sub == 9,
                            1.0,
                            np.where(sub > 0, h, 1.0 - h) * np.where(sub > 1, h, 1.0 - h),
                        )
                    )
                    expected = np.where(mask[:, cols], 0.0, v).sum()
                    np.testing.assert_allclose(got[0], expected, atol=2e-8, rtol=1e-12)

    def test_score_cache_borrows_rotates_and_consumes_once(self):
        for fixed, m in ((False, 73), (False, 11), (True, 73), (True, 11)):
            with self.subTest(fixed=fixed, m=m):
                _, g, p, q = scoringFixture("packed")
                a = p[:0] if fixed else p
                s = functions.sqpState(a, q, m, 17, fixed=fixed, score=True)
                ref = functions.sqpState(a, q, m, 17, fixed=fixed)
                self.assertEqual(np.shares_memory(s["q"], s["hp"]), not fixed and m == 73)
                pr, p1 = (None, None) if fixed else (np.empty_like(p), np.empty_like(p))
                qr, q1 = np.empty_like(q), np.empty_like(q)
                for _ in range(2):
                    ll = functions._sqpScore(g, p, q, s)
                    np.testing.assert_allclose(
                        ll, kernels.loglikeMissing(g, p, q), atol=2e-8, rtol=1e-12
                    )
                    self.assertFalse(np.shares_memory(s["q"], q1))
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

    def test_scored_workspaces_and_cache_remain_bounded(self):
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

        x, _, p, q = scoringFixture("packed")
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
                result = functions.sqpRun(
                    g, p.copy(), q.copy(), nrm, None, dict(iter=1, tole=1e-10, check=1, quiet=True)
                )
            self.assertEqual(calls, [q.nbytes <= limit])
            self.assertTrue(np.isfinite(result["like"]))

    def test_cached_q_is_invalidated_by_buffer_data_fold_weights_or_labels(self):
        _, g, p, q = scoringFixture("packed")
        for change in ("p_buf", "q_buf", "data", "view", "fold", "weights", "labels"):
            with self.subTest(change=change):
                x = kernels.foldView(g, 0, 3, 1881) if change == "fold" else g
                s = functions.sqpState(p, q, 11, 17, score=True)
                functions._sqpScore(x, p, q, s)
                s["q"].fill(np.nan)
                a, b, kw = p, q, {}
                if change == "p_buf":
                    a = p.copy()
                elif change == "q_buf":
                    b = q.copy()
                elif change == "data":
                    data = g["data"].copy()
                    data[8, 0] ^= 3
                    x = kernels.packedGenotypes(data, q.shape[0])
                elif change == "view":
                    x = kernels.foldView(g, 1, 3, 1881)
                elif change == "fold":
                    x["fold"] = 1
                elif change == "weights":
                    kw = {
                        "markers": np.array([0, 3, 7, 11, 31, 68], np.uint32),
                        "weights": np.array([1, 2, 3, 0, 2, 4], np.uint32),
                    }
                else:
                    y = np.zeros(q.shape[0], np.uint8)
                    y[:17] = 1
                    kw = {"y": y}
                out, ref = np.empty_like(q), np.empty_like(q)
                functions.sqpMap(x, a, b, None, ref, functions.sqpState(a, b, 11, 17), **kw)
                with patch.object(sqp, "updateBlas", wraps=sqp.updateBlas) as call:
                    functions.sqpMap(x, a, b, None, out, s, **kw)
                self.assertTrue(any(c.args[9] for c in call.call_args_list))
                np.testing.assert_allclose(out, ref, atol=2e-10, rtol=2e-12)
                self.assertNotIn("src", s)

    def test_scoring_rejects_unsupported_modes_and_skips_supervised_runs(self):
        _, g, p, q = scoringFixture("packed")
        y = np.zeros(q.shape[0], np.uint8)
        y[:17] = 1
        s = functions.sqpState(p, q, 11, 17, score=True)
        _, gl, _, _ = scoringFixture("likelihood")
        u = np.array([0, 3], np.uint32)
        for x, args in ((gl, {}), (g, {"y": y}), (g, {"markers": u}), (g, {"weights": u})):
            with self.assertRaisesRegex(ValueError, "unweighted genotypes"):
                functions.sqpMap(x, p, q, None, np.empty_like(q), s, score=True, **args)

        for is_gl, q_side, kw in (
            (True, True, {}),
            (False, False, {}),
            (False, True, {"markers": u, "weights": u}),
        ):
            x = np.ones((73, 141, 3), np.float32) if is_gl else g["data"]
            out = np.empty_like(q if q_side else p)
            h, grad = np.empty((out.shape[0], 3, 3)), np.empty_like(out)
            with self.assertRaisesRegex(ValueError, "unweighted genotype Q"):
                cpuSqp(x, p, q, out, h, grad, q_side, is_gl, score=True, **kw)

        functions._sqpScore(g, p, q, s)
        with self.assertRaisesRegex(ValueError, "paired"):
            functions.sqpMap(g, p, q, None, np.empty_like(q), s, weights=np.ones(2, np.uint32))
        self.assertNotIn("src", s)

        state = functions.sqpState
        for kind in ("packed", "likelihood"):
            x_k, g_k, p_k, q_k = scoringFixture(kind)
            if kind == "packed":
                x_k[0, 11] = 1
                g_k = packGenotypes(x_k)
            y_k = np.zeros(q_k.shape[0], np.uint8)
            y_k[:17] = 1
            kernels.superQ(q_k, y_k)
            expected = q_k[y_k > 0].copy()
            nr = (
                2.0 * (x_k != 9).sum(axis=0)
                if kind == "packed"
                else np.full(q_k.shape[0], 2.0 * p_k.shape[0])
            )
            fn = functions.likelihoodRun if kind == "likelihood" else functions.sqpRun
            run = {"iter": 1, "tole": 0.0, "check": 10, "quiet": True, "n_chunk": 17}
            with (
                self.subTest(kind=kind),
                patch.object(functions, "sqpState", wraps=state) as alloc,
                patch.object(
                    functions, "_sqpScore", side_effect=AssertionError("supervised score")
                ),
            ):
                result = fn(g_k, p_k, q_k, nr, y_k, run)
            self.assertFalse(alloc.call_args.kwargs.get("score", False))
            self.assertTrue(np.isfinite(result["like"]))
            np.testing.assert_array_equal(q_k[y_k > 0], expected)

    def test_backtracking_reuses_first_map_and_invalidates_on_fold_change(self):
        for mode in ("joint", "fixed", "supervised"):
            with self.subTest(mode=mode):
                _, g, p, q = scoringFixture("likelihood")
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
                self.assertTrue(first and np.isfinite(ll))
                np.testing.assert_array_equal(q1, qr)
                if not fixed:
                    np.testing.assert_array_equal(p1, pr)
                self.assertNotIn("base_src", s)

        _, g, p, q = scoringFixture("likelihood")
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


### Check CPU simplex boundary pivots, rank recovery, and projection invariants
class QConstraintsTest(unittest.TestCase):
    def test_sqp_boundary_pivots_and_ill_conditioned_recovery(self):
        g, p, q = rankFixture()
        packed = packGenotypes(g)
        out = np.empty_like(q)
        functions.sqpMap(
            packed, p, q, None, out, functions.sqpState(np.empty((0, 5)), q, fixed=True)
        )
        assertValid(p, out)
        self.assertGreater(
            kernels.loglikeMissing(packed, p, out), kernels.loglikeMissing(packed, p, q) + 0.1
        )

        g, p, q = curvedFixture()
        expected = referenceQStep(g, p, q)
        self.assertGreater(expected[0, 1], 1e-5)
        p_rep = np.tile(p, (1000, 1))
        geno = packGenotypes(np.tile(g, (1000, 1)))
        out = np.empty_like(q)
        functions.sqpMap(
            geno, p_rep, q, None, out, functions.sqpState(np.empty((0, 3)), q, fixed=True)
        )
        np.testing.assert_allclose(out, expected, atol=1e-10, rtol=0.0)
        self.assertGreater(
            kernels.loglikeMissing(geno, p_rep, out), kernels.loglikeMissing(geno, p_rep, q)
        )

    def test_als_em_qn_and_zal_preserve_interior_and_boundary_constraints(self):
        for k in (2, 3, 5, 7, 16, 128):
            with self.subTest(als_k=k):
                rows = boundaryRows(k).astype(np.float32)
                q = rows.copy()
                svd.projectQ(q)
                np.testing.assert_allclose(
                    q, normalizeRows(rows), atol=4 * np.finfo(np.float32).eps, rtol=0.0
                )
                p_out, q_out = utils._finishALS(rows, rows)
                assertValid(p_out, q_out)
                np.testing.assert_allclose(
                    q_out, normalizeRows(rows.astype(float)), atol=1e-15, rtol=0
                )
                np.testing.assert_allclose(q_out[3:], normalizeRows(np.eye(k)), atol=1e-15, rtol=0)
                self.assertTrue(np.all((q_out > 0.0) & (q_out < 1.0)))
                p_gl, q_gl = utils._finishALS(rows, q_out, gl=True)
                assertValid(p_gl, q_gl)
                self.assertTrue(np.all(q_gl >= 1e-5))

        g = D.copy()
        q_b = Q.copy()
        q_b[:K] = np.eye(K)
        g[::13, ::7] = 9
        p_ref, q_ref = referenceEmMap(g, P, q_b)
        geno = packGenotypes(g)
        p1, p2 = np.empty_like(P), np.empty_like(P)
        q1, q2, t = np.empty_like(q_b), np.empty_like(q_b), np.zeros_like(q_b)
        kernels.accelP(geno, P, p1, q_b, t)
        kernels.accelQ(q_b, q1, t)
        np.testing.assert_allclose(p1, p_ref, atol=3e-12, rtol=3e-12)
        np.testing.assert_allclose(q1, q_ref, atol=3e-12, rtol=3e-12)
        self.assertFalse(np.any(t))
        p0, q0 = P.copy(), q_b.copy()
        functions.quasi(geno, p0, q0, t, p1, p2, q1, q2, None)
        assertValid(p0, q0)
        self.assertTrue(np.all((q0 > 0.0) & (q0 < 1.0)))

        q_e = np.full((4, 3), 1 / 3)
        q1_e, q2_e, t_e = np.zeros_like(q_e), np.zeros_like(q_e), np.zeros_like(q_e)
        kernels.accelQ(q_e, q1_e, t_e)
        np.testing.assert_array_equal(q1_e, q_e)
        q1_e.fill(0.0)
        kernels.extrapolateQ(q_e, q1_e, q2_e)
        np.testing.assert_array_equal(q1_e, q_e)
        q1_e.fill(0.0)
        kernels.jumpQ(q_e, q1_e, q2_e)
        np.testing.assert_array_equal(q_e, np.full_like(q_e, 1 / 3))

        for k in (3, 5, 7, 16):
            rows = boundaryRows(k)
            v = np.full((1, rows.size), 0.25, dtype=np.float32)
            out = rows.copy()
            shared.zalCorrectQ(v, out, np.ones(1, dtype=np.float32))
            np.testing.assert_allclose(out, normalizeRows(rows - 0.25), atol=1e-15, rtol=0.0)


### Check CUDA boundary pivots, rank recovery, and ZAL constraints against CPU
class CudaQConstraintsTest(unittest.TestCase):
    def test_cuda_boundary_pivots_rank_recovery_and_zal_match_cpu(self):
        with cudaSession() as cp:
            g, p, q = rankFixture()
            packed = packGenotypes(g)
            d = gpu._residentBackend(cp, np, packed, p, q)
            out = cp.empty_like(d["Q"])
            gpu._residentQMap(d, d["P"], d["Q"], out)
            got = out.get()
            assertValid(p, got)
            self.assertGreater(
                kernels.loglikeMissing(packed, p, got), kernels.loglikeMissing(packed, p, q) + 0.1
            )

            g, p, q = curvedFixture()
            expected = referenceQStep(g, p, q)
            self.assertGreater(expected[0, 1], 1e-5)
            d = gpu._residentBackend(
                cp, np, packGenotypes(np.tile(g, (1000, 1))), np.tile(p, (1000, 1)), q
            )
            out = cp.empty_like(d["Q"])
            gpu._residentQMap(d, d["P"], d["Q"], out)
            np.testing.assert_allclose(out.get(), expected, atol=1e-10, rtol=0.0)

            for k in (3, 5, 7, 16):
                rows = boundaryRows(k)
                v = np.full((1, rows.size), 0.25, dtype=np.float32)
                x = cp.asarray(rows)
                gpu._zalCorrect(
                    cp, x, cp.asarray(v), cp.asarray(np.ones(1, dtype=np.float32)), nrm=True
                )
                np.testing.assert_allclose(
                    x.get(), normalizeRows(rows - 0.25), atol=1e-15, rtol=0.0
                )

    def test_sqp_boundary_ancestry_matches_cpu_and_respects_likelihood(self):
        with cudaSession() as cp:
            for k in (3, 5, 7):
                rng = np.random.default_rng(937 + k)
                m, n = 127, 37
                p = rng.uniform(0.1, 0.9, (m, k))
                q = rng.dirichlet(np.ones(k), n)
                q[:k] = np.eye(k)
                g = rng.binomial(2, p @ q.T).astype(np.uint8)
                g[::13, ::7] = 9
                packed = packGenotypes(g)
                p1, q1 = np.empty_like(p), np.empty_like(q)
                functions.sqpMap(packed, p, q, p1, q1, functions.sqpState(p, q, m, n))
                d = gpu._residentBackend(cp, np, packed, p, q, mixed=True)
                pd, qd = cp.empty_like(d["P"]), cp.empty_like(d["Q"])
                d["map"](d, d["P"], d["Q"], pd, qd)
                np.testing.assert_allclose(pd.get(), p1, atol=2e-8, rtol=2e-8)
                np.testing.assert_allclose(qd.get(), q1, atol=2e-8, rtol=2e-8)
                d["map"](d, d["P"], d["Q"], pd, qd, mixed=True)
                assertValid(pd.get(), qd.get())
                before = kernels.loglikeMissing(packed, p, q)
                result = gpu.sqpRun(
                    packed,
                    p,
                    q,
                    (2 * np.count_nonzero(g != 9, axis=0)).astype(float),
                    None,
                    {"iter": 8, "tole": 0.0, "quiet": True, "check": 1},
                    L0=before,
                )
                assertValid(p, q)
                final = kernels.loglikeMissing(packed, p, q)
                self.assertGreaterEqual(final, before)
                self.assertAlmostEqual(final, result["like"], places=7)


if __name__ == "__main__":
    unittest.main()
