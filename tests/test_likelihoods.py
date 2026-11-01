"""Regression tests for likelihoods."""

__author__ = "Jonas Meisner"

import gzip
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import (
    bootstrapStep,
    cpuSqp,
    cudaAux,
    cudaEmpty,
    foldMask,
    loadCupy,
    makeLikelihoodFixture,
    packGenotypes,
    referenceEmMap,
    writeBeagle,
)

from fastmixture2 import defaults, functions, gpu, kernels, shared, svd, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.gpu import _likelihoodBacktrackProposal
from fastmixture2.main import buildParser


### Check likelihoods
class LikelihoodsTest(unittest.TestCase):
    def test_unsupported_k_is_rejected_before_cpu_refinement_or_initialization(self):
        _, G, _, _ = makeLikelihoodFixture(M=7, N=5, K=3)
        rng = np.random.default_rng(7)
        nrm = np.full(5, 14.0)
        for K in (0, 129):
            P = np.full((7, K), 0.5)
            Q = np.full((5, K), 1.0 / max(1, K))
            calls = (
                lambda: functions.likelihoodRun(G, P, Q, nrm, None, {}),
                lambda: functions.hybridRun(G, P, Q, nrm, None, {}),
                lambda: functions.bootRun(G, P, Q, None, rng, {}),
                lambda: utils.initializeUnsupervised(G, K, rng),
                lambda: app.cvRun(G, P, Q, nrm, K, rng, {}),
            )
            for i, call in enumerate(calls):
                with self.subTest(K=K, entry=i), self.assertRaisesRegex(ValueError, "K=1..128"):
                    call()
                np.testing.assert_array_equal(P, np.full((7, K), 0.5))
                np.testing.assert_array_equal(Q, np.full((5, K), 1.0 / max(1, K)))

    def test_likelihood_sqp_uses_updated_supervised_q_for_p(self):
        _, G, P, Q = makeLikelihoodFixture(M=31, N=19, K=3)
        y = np.zeros(Q.shape[0], dtype=np.uint8)
        y[:3] = (1, 2, 3)
        kernels.superQ(Q, y)
        for fold in (False, True):
            X = kernels.foldView(G, 1, 4, 81) if fold else G
            f, n, seed = (1, 4, 81) if fold else (-1, 1, 0)
            for fixed in (False, True):
                with self.subTest(fold=fold, fixed=fixed):
                    S = functions.sqpState(P, Q, 31, 19, fixed=fixed)
                    po = None if fixed else np.empty_like(P)
                    qo, ref = np.empty_like(Q), np.empty_like(Q)
                    r = defaults.LIKELIHOOD_TRUST_RADIUS
                    cpuSqp(
                        X["data"],
                        P,
                        Q,
                        ref,
                        S["hq"],
                        S["gq"],
                        q_side=True,
                        B=S["B"],
                        gl=True,
                        radius=r,
                        samples=Q.shape[0],
                        fold=f,
                        folds=n,
                        seed=seed,
                    )
                    kernels.superQ(ref, y)
                    functions.sqpMap(X, P, Q, po, qo, S, y)
                    np.testing.assert_allclose(qo, ref, atol=2e-13, rtol=0)
                    if not fixed:
                        expected = np.empty_like(P)
                        cpuSqp(
                            X["data"],
                            P,
                            ref,
                            expected,
                            S["hp"],
                            S["gp"],
                            q_side=False,
                            gl=True,
                            radius=r,
                            fold=f,
                            folds=n,
                            seed=seed,
                        )
                        np.testing.assert_allclose(po, expected, atol=2e-13, rtol=0)

    def test_likelihood_failed_zal_reuses_the_intact_first_map(self):
        scan, back = functions.sqpMap, functions._likelihoodBacktrack
        for K, cached, fixed, supervised, fold in product(
            (3, 4), (False, True), (False, True), (False, True), (False, True)
        ):
            with self.subTest(K=K, cached=cached, fixed=fixed, supervised=supervised, fold=fold):
                x = np.broadcast_to(np.array([0.25, 0.5, 0.25], np.float32), (137, 53, 3)).copy()
                G = kernels.likelihoodData(x)
                if fold:
                    G = kernels.foldView(G, 1, 3, 1881)
                P, Q = np.full((137, K), 0.5), np.full((53, K), 1.0 / K)
                y = None
                if supervised:
                    y = np.zeros(Q.shape[0], np.uint8)
                    y[:7] = np.arange(7) % K + 1
                    kernels.superQ(Q, y)
                x.flags.writeable = P.flags.writeable = Q.flags.writeable = False
                L = kernels.loglike(G, P, Q)
                pr, qr = None if fixed else np.empty_like(P), np.empty_like(Q)
                scan(G, P, Q, pr, qr, functions.sqpState(P, Q, 11, 17, fixed=fixed), y)

                def run(old):
                    S = functions.sqpState(P, Q, 11, 17, fixed=fixed)
                    S.update(Z=functions.zalState(P[:0] if fixed else P, Q), tol=0.0)
                    if cached:
                        S["base"] = None if fixed else np.empty_like(P), np.empty_like(Q)
                    p1, p2 = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
                    q1, q2 = np.empty_like(Q), np.empty_like(Q)
                    like = MagicMock(wraps=kernels.loglike)

                    def fallback(*a, **kw):
                        self.assertTrue(kw["ready"])
                        self.assertEqual(q1.tobytes(), qr.tobytes())
                        if not fixed:
                            self.assertEqual(p1.tobytes(), pr.tobytes())
                        kw["ready"] = not old
                        return back(*a, **kw)

                    with (
                        patch.object(functions, "sqpMap", wraps=scan) as maps,
                        patch.object(functions, "_zalSolve", return_value=None) as solve,
                        patch.object(
                            functions, "_likelihoodBacktrack", side_effect=fallback
                        ) as call,
                        patch.object(kernels, "blend", wraps=kernels.blend) as blend,
                    ):
                        out = functions._likelihoodSqpCandidate(
                            G, P, Q, p1, p2, q1, q2, S, like, L, y, fixed
                        )
                    solve.assert_called_once()
                    call.assert_called_once()
                    self.assertEqual(maps.call_count, 2 + int(old and not cached))
                    n = defaults.LIKELIHOOD_BACKTRACK_STEPS
                    self.assertEqual(like.call_count, 2 + n)
                    self.assertEqual(blend.call_count, n * (1 if fixed else 2))
                    self.assertNotIn("base_src", S)
                    self.assertFalse(out[1])
                    self.assertFalse(functions.scoreImproves(out[0], L))
                    self.assertEqual(out[0], kernels.loglike(G, P if fixed else p2, q2))
                    return out, (p1, p2, q1, q2)

                a, b = run(False), run(True)
                self.assertEqual(a[0], b[0])
                for u, v in zip(a[1], b[1]):
                    if u is not None:
                        self.assertEqual(u.tobytes(), v.tobytes())

    def test_likelihood_sqp_shards_match_full_map(self):
        _, G, P, Q = makeLikelihoodFixture(M=31, N=19, K=3)
        for fold in (False, True):
            X = kernels.foldView(G, 1, 4, 81) if fold else G
            p_ref, q_ref = np.empty_like(P), np.empty_like(Q)
            functions.sqpMap(X, P, Q, p_ref, q_ref, functions.sqpState(P, Q))
            for fixed in (False, True):
                with (
                    self.subTest(fold=fold, fixed=fixed),
                    patch.object(defaults, "SQP_SAMPLE_WORKSPACE_BYTES", 5 * 12 * 8),
                ):
                    S = functions.sqpState(P, Q, 7, 5, fixed=fixed)
                    po, qo = None if fixed else np.empty_like(P), np.empty_like(Q)
                    functions.sqpMap(X, P, Q, po, qo, S)
                    np.testing.assert_allclose(qo, q_ref, atol=2e-13, rtol=0)
                    if not fixed:
                        np.testing.assert_allclose(po, p_ref, atol=2e-13, rtol=0)

    def test_likelihood_zal_safeguards_preserve_accepted_state(self):
        _, G, P, Q = makeLikelihoodFixture(M=13, N=9, K=3)
        cases = (
            (True, (12.0,), (12.0, True), False),
            (True, (float("nan"), 11.0), (11.0, False), True),
            (False, (11.0,), (11.0, False), True),
            (True, (10.1, 10.2), (10.2, False), True),
            (True, (10.2, 10.1), (10.2, True), False),
            (True, (9.0, 9.5), (10.3, True), True),
        )
        for cuda in (False, True):
            for fixed in (False, True):
                for ok, scores, expected, reset in cases:
                    with self.subTest(cuda=cuda, fixed=fixed, ok=ok, scores=scores):
                        p1, p2 = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
                        q1, q2 = np.empty_like(Q), np.empty_like(Q)
                        Z = functions.zalState(P[:0] if fixed else P, Q)
                        Z["n"] = 2
                        S = functions.sqpState(P, Q, fixed=fixed)
                        S.update(Z=Z, tol=0.5)
                        if cuda:
                            D = {
                                "cp": np,
                                "gl": True,
                                "base": None,
                                "Z": Z,
                                "sqp": lambda _D, p, q, po, qo, _mixed=False: functions.sqpMap(
                                    G, p, q, po, qo, S
                                ),
                                "sqp_q": lambda _D, p, q, qo, _mixed=False: functions.sqpMap(
                                    G, p, q, None, qo, S
                                ),
                                "likelihood": MagicMock(side_effect=scores),
                            }
                            mod, name = gpu, "_likelihoodBacktrackProposal"
                        else:
                            mod, name = functions, "_likelihoodBacktrack"
                        p0, q0 = P.copy(), Q.copy()
                        with (
                            patch.object(mod, "_zalExtrapolate", return_value=ok),
                            patch.object(mod, name, return_value=(10.3, True)) as fallback,
                        ):
                            if cuda:
                                out = gpu._sqpProposal(
                                    np, D, P, Q, p1, p2, q1, q2, Z, 10.0, False, fixed, 0.5
                                )
                            else:
                                out = functions._likelihoodSqpCandidate(
                                    G,
                                    P,
                                    Q,
                                    p1,
                                    p2,
                                    q1,
                                    q2,
                                    S,
                                    MagicMock(side_effect=scores),
                                    10.0,
                                    fixed=fixed,
                                )
                        self.assertEqual(out, expected)
                        self.assertEqual(Z["n"], 0 if reset else 2)
                        self.assertEqual(fallback.call_count, int(scores == (9.0, 9.5)))
                        np.testing.assert_array_equal(P, p0)
                        np.testing.assert_array_equal(Q, q0)

    def test_likelihood_cuda_zal_refinement_when_available(self):
        cp = loadCupy()
        _, G, P, Q = makeLikelihoodFixture(M=83, N=37, K=3)
        y = np.zeros(Q.shape[0], dtype=np.uint8)
        y[:3] = (1, 2, 3)
        kernels.superQ(Q, y)
        for stream in (False, True):
            for fold in (False, True):
                for fixed in (False, True):
                    with self.subTest(fold=fold, fixed=fixed):
                        X = kernels.foldView(G, 1, 4, 81) if fold else G
                        if stream:
                            D = gpu._likelihoodStreamedBackend(
                                cp,
                                np,
                                X,
                                P,
                                Q,
                                max_bytes=13 * 37 * 12,
                                prefetch=False,
                                exact=True,
                                fixed=fixed,
                            )
                        else:
                            D = gpu._likelihoodResidentBackend(cp, np, X, P, Q, fixed=fixed)
                        gpu._prepareOptimizer(D, y, fixed)
                        p, q = D["P"], D["Q"]
                        p1, p2, q1, q2 = (D[x] for x in ("p1", "p2", "q1", "q2"))
                        L = D["likelihood"](D, p, q)
                        for _ in range(5):
                            val, first = gpu._sqpProposal(
                                cp, D, p, q, p1, p2, q1, q2, D["Z"], L, False, fixed
                            )
                            self.assertGreater(val, L)
                            if first:
                                if not fixed:
                                    p, p1 = p1, p
                                q, q1 = q1, q
                            else:
                                if not fixed:
                                    p, p2 = p2, p
                                q, q2 = q2, q
                            L = val
                            ph, qh = cp.asnumpy(p), cp.asnumpy(q)
                            np.testing.assert_allclose(qh.sum(axis=1), 1.0, atol=2e-13, rtol=0)
                            np.testing.assert_array_equal(qh[:3], Q[:3])
                            self.assertTrue(np.all((ph >= 1e-5) & (ph <= 1 - 1e-5)))
                            self.assertTrue(np.all(qh > 0))
                            self.assertAlmostEqual(L, kernels.loglike(X, ph, qh), delta=2e-8)
                            if fixed:
                                np.testing.assert_array_equal(ph, P)
                        self.assertEqual(D["Z"]["up"].size, 0 if fixed else 3 * P.size)
        cp.get_default_memory_pool().free_all_blocks()

    def test_likelihood_score_bounds_accumulation_error(self):
        M, N = 8193, 257
        x = np.float32(1.0 / 3.0)
        G = kernels.likelihoodData(np.full((M, N, 3), x, dtype=np.float32))
        P = np.full((M, 3), 0.5)
        Q = np.full((N, 3), 1.0 / 3.0)
        ref = M * N * np.log(float(x))
        self.assertAlmostEqual(kernels.loglike(G, P, Q), ref, delta=1e-7)

    def test_vector_scores_match_reference_at_sample_tails_and_bounds(self):
        rng = np.random.default_rng(1702)
        for N, K in product((1, 7, 8, 63, 64, 65, 511, 512, 513), (1, 3, 5, 10, 16, 17)):
            L = rng.dirichlet([0.3, 0.4, 0.5], (7, N)).astype(np.float32)
            L[0] = [0.0, 0.0, 1.0]
            L[1] = [1.0, 0.0, 0.0]
            L[2] = np.float32(1 / 3)
            P = rng.uniform(0.02, 0.98, (7, K))
            P[0], P[1] = 1e-5, 1.0 - 1e-5
            Q = rng.dirichlet(np.ones(K), N)
            G = kernels.likelihoodData(L)
            h = np.clip(P @ Q.T, 1e-5, 1.0 - 1e-5)
            x = L.astype(np.float64)
            v = np.log(x[:, :, 0] * (1 - h) ** 2 + 2 * x[:, :, 1] * h * (1 - h) + x[:, :, 2] * h**2)
            for fold in (False, True):
                X = kernels.foldView(G, 1, 3, 71) if fold else G
                ref = np.where(foldMask((7, N), 1, 3, 71), 0.0, v).sum() if fold else v.sum()
                with self.subTest(N=N, K=K, fold=fold):
                    np.testing.assert_allclose(kernels.loglike(X, P, Q), ref, atol=2e-8, rtol=2e-13)

    def test_likelihood_streamed_sqp_maps_match_cpu_when_available(self):
        cp = loadCupy()
        for K in (3, 4, 8, 16):
            _, G, P, Q = makeLikelihoodFixture(M=83, N=37, K=K)
            G["data"][2] = np.float32(1.0 / 3.0)
            G["data"][:, 3] = np.float32(1.0 / 3.0)
            for fold in (False, True):
                X = kernels.foldView(G, 1, 4, 81) if fold else G
                S = functions.sqpState(P, Q)
                p_ref, q_ref = np.empty_like(P), np.empty_like(Q)
                functions.sqpMap(X, P, Q, p_ref, q_ref, S)
                for fixed in (False, True):
                    with self.subTest(K=K, fold=fold, fixed=fixed):
                        D = gpu._likelihoodStreamedBackend(
                            cp,
                            np,
                            X,
                            P,
                            Q,
                            max_bytes=13 * 37 * 12,
                            prefetch=False,
                            exact=True,
                            fixed=fixed,
                        )
                        p_out, q_out = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                        for _ in range(2):
                            if fixed:
                                D["sqp_q"](D, D["P"], D["Q"], q_out)
                            else:
                                D["sqp"](D, D["P"], D["Q"], p_out, q_out)
                                np.testing.assert_allclose(
                                    cp.asnumpy(p_out), p_ref, atol=2e-10, rtol=2e-10
                                )
                            np.testing.assert_allclose(
                                cp.asnumpy(q_out), q_ref, atol=2e-10, rtol=2e-10
                            )
                            L = D["likelihood"](D, D["P"], D["Q"])
                            np.testing.assert_allclose(
                                L, kernels.loglike(X, P, Q), atol=1e-8, rtol=1e-12
                            )

                            # Exercise shared statistics after an EM rescue
                            D["map_q"](D, D["P"], D["Q"], q_out)
                        del D, p_out, q_out
                        gpu._releaseCuda(cp)

    def test_beagle_output_metadata_uses_counted_allele(self):
        _, X, _, _ = makeLikelihoodFixture(M=2, N=2)
        L = X["data"]
        L3 = np.empty((2, 2, 3))
        L3[:] = L
        with tempfile.TemporaryDirectory() as dr:
            pth = Path(dr) / "tiny.beagle.gz"
            writeBeagle(pth, L3)
            self.assertEqual(list(utils.sampleRows(beagle=pth)), [("i0", "i0"), ("i1", "i1")])
            self.assertEqual(
                list(utils.variantRows(beagle=pth)), [("m0", "C", "A"), ("m1", "C", "A")]
            )
            with tempfile.TemporaryFile(mode="w+b") as meta:
                utils.readBeagle(pth, meta=meta)
                with patch.object(
                    utils.gzip, "open", side_effect=AssertionError("Beagle reopened")
                ):
                    self.assertEqual(
                        list(utils.variantRows(meta=meta)), [("m0", "C", "A"), ("m1", "C", "A")]
                    )

    def test_called_likelihoods_match_genotype_maps(self):
        G, _, P, Q = makeLikelihoodFixture()
        L = np.zeros((*G.shape, 3), dtype=np.float32)
        np.put_along_axis(L, G[..., None], 1.0, axis=2)
        X = kernels.likelihoodData(np.ascontiguousarray(L))
        called = packGenotypes(G)
        p0, p1 = np.empty_like(P), np.empty_like(P)
        q0, q1 = np.zeros_like(Q), np.zeros_like(Q)
        kernels.accelP(called, P, p0, Q, q0)
        kernels.accelP(X, P, p1, Q, q1)
        np.testing.assert_allclose(p0, p1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(q0, q1, atol=1e-11)
        offset = np.count_nonzero(G == 1) * np.log(2.0)
        np.testing.assert_allclose(
            kernels.loglike(X, P, Q) - kernels.loglike(called, P, Q), offset, atol=1e-10
        )

    def test_uniform_likelihoods_are_algebraically_neutral(self):
        rng = np.random.default_rng(211)
        flat = np.float32(1.0 / 3.0)
        for K in (2, 5, 16):
            M, N = 19, 7
            L = np.full((M, N, 3), flat, dtype=np.float32)
            G = kernels.likelihoodData(L)
            P = rng.uniform(0.1, 0.9, (M, K))
            Q = rng.uniform(0.2, 1.0, (N, K))
            Q /= Q.sum(axis=1, keepdims=True)
            P_alt = rng.uniform(0.1, 0.9, (M, K))
            Q_alt = rng.uniform(0.2, 1.0, (N, K))
            Q_alt /= Q_alt.sum(axis=1, keepdims=True)

            self.assertEqual(kernels.loglike(G, P, Q), kernels.loglike(G, P_alt, Q_alt))
            train = kernels.foldView(G, 1, 5, 1881)
            self.assertEqual(kernels.loglike(train, P, Q), kernels.loglike(train, P_alt, Q_alt))

            P1, Q1, T = np.empty_like(P), np.empty_like(Q), np.zeros_like(Q)
            kernels.accelP(G, P, P1, Q, T)
            kernels.accelQ(Q, Q1, T)
            np.testing.assert_allclose(P1, P, atol=2e-15, rtol=0.0)
            np.testing.assert_allclose(Q1, Q, atol=2e-15, rtol=0.0)

            B = functions.simplexBasis(K)
            p_out, q_out = np.empty_like(P), np.empty_like(Q)
            p_hess, p_grad = np.empty((M, K, K)), np.empty_like(P)
            q_hess, q_grad = np.empty((N, K, K)), np.empty_like(Q)
            cpuSqp(L, P, Q, p_out, p_hess, p_grad, q_side=False, gl=True)
            cpuSqp(L, P, Q, q_out, q_hess, q_grad, q_side=True, B=B, gl=True)
            np.testing.assert_array_equal(p_hess, 0.0)
            np.testing.assert_array_equal(p_grad, 0.0)
            np.testing.assert_array_equal(q_hess, 0.0)
            np.testing.assert_array_equal(q_grad, 0.0)
            np.testing.assert_allclose(p_out, P, atol=2e-15, rtol=0.0)
            np.testing.assert_allclose(q_out, Q, atol=2e-15, rtol=0.0)

            f = np.empty(M, dtype=np.float32)
            empty = np.empty_like(f)
            X = np.empty((M, N), dtype=np.float32)
            kernels.estimateFreq(G, f)
            kernels.estimateFreq(G, empty, -1.0)
            svd.likelihoodChunk(L, X, f, 0)
            np.testing.assert_array_equal(f, 0.5)
            np.testing.assert_array_equal(empty, -1.0)
            np.testing.assert_array_equal(X, 0.0)

    def test_likelihood_q_trust_projection_preserves_bounds(self):
        for K in range(2, 17):
            _, G, P, Q = makeLikelihoodFixture(M=13, N=4, K=K)
            Q[0] = 0.0
            Q[0, 0] = 1.0
            Q[1] = np.arange(1, K + 1, dtype=np.float64)
            Q[1] /= Q[1].sum()
            B = functions.simplexBasis(K)
            for radius in (0.0, 1e-12, 0.02, 1.0, np.inf):
                out = np.empty_like(Q)
                hess, grad = np.empty((4, K, K)), np.empty_like(Q)
                cpuSqp(
                    G["data"],
                    P,
                    Q,
                    out,
                    hess,
                    grad,
                    q_side=True,
                    B=B,
                    gl=True,
                    radius=radius,
                    samples=4,
                    fold=1,
                    folds=5,
                    seed=1881,
                )
                self.assertGreaterEqual(np.min(out), 1e-05 - 2e-16)
                self.assertLessEqual(np.max(out), 1.0 - (K - 1) * 1e-05 + 2e-15)
                np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=2e-15, rtol=0.0)

    def test_likelihood_bootstrap_map_matches_materialized_markers(self):
        _, G, P, Q = makeLikelihoodFixture(M=60, N=20)
        rng = np.random.default_rng(73)
        u, w = functions.bootWeights(60, 11, rng)
        s = np.repeat(u, w)
        dup = kernels.likelihoodData(np.ascontiguousarray(G["data"][s]))
        idx = np.arange(60, dtype=np.uint32)
        one = np.ones(60, dtype=np.uint32)
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                p, q = P.copy(), Q.copy()
                p_exp, q_exp = P[s].copy(), Q.copy()
                L = bootstrapStep(G, p, q, u, w, fixed)
                L_exp = bootstrapStep(dup, p_exp, q_exp, idx, one, fixed)
                np.testing.assert_allclose(p[s], p_exp, atol=2e-12, rtol=2e-12)
                np.testing.assert_allclose(q, q_exp, atol=2e-12, rtol=2e-12)
                np.testing.assert_allclose(L, L_exp, atol=1e-10, rtol=2e-12)
                if fixed:
                    np.testing.assert_array_equal(p, P)

    def test_likelihood_em_excludes_uniform_pairs_with_fold_and_bootstrap_weights(self):
        _, G, P, Q = makeLikelihoodFixture(M=13, N=7, K=3)
        L = G["data"]
        flat = np.float32(1 / 3)
        L[0], L[:, :2] = flat, flat
        L[2, 1, 1] = np.nextafter(flat, np.float32(1))
        u = np.array([0, 2, 4, 7, 11], np.uint32)
        w = np.array([4, 3, 1, 2, 2], np.uint32)
        for fold, weighted, tiled in product((False, True), (False, True), (False, True)):
            with (
                self.subTest(fold=fold, weighted=weighted, tiled=tiled),
                patch.object(defaults, "EM_TILED_MIN_SAMPLES", 0 if tiled else 10**9),
            ):
                X = kernels.foldView(G, 1, 4, 1881) if fold else G
                raw = L.copy()
                if fold:
                    raw[foldMask(L.shape[:2], 1, 4, 1881)] = flat
                s = np.repeat(u, w) if weighted else np.arange(P.shape[0])
                pr, qr = referenceEmMap(raw[s], P[s], Q)
                po, qo, t = P.copy(), np.empty_like(Q), np.zeros_like(Q)
                if weighted:
                    kernels.batchW(X, P, po, Q, t, u, w)
                else:
                    kernels.accelP(X, P, po, Q, t)
                if not fold:
                    self.assertTrue(np.all(t[1] > 0))
                kernels.accelQ(Q, qo, t)
                np.testing.assert_allclose(po[s], pr, atol=2e-13, rtol=0)
                np.testing.assert_allclose(qo, qr, atol=2e-13, rtol=0)
                np.testing.assert_array_equal(po[0], P[0])
                np.testing.assert_array_equal(qo[0], Q[0])
                t.fill(0)
                if weighted:
                    kernels.stepBatchW(X, P, Q, t, u, w)
                else:
                    kernels.stepQ(X, P, Q, t)
                kernels.accelQ(Q, qo, t)
                np.testing.assert_allclose(qo, qr, atol=2e-13, rtol=0)

    def test_uniform_markers_do_not_change_em_updates(self):
        _, G, P, Q = makeLikelihoodFixture(M=11, N=7, K=3)
        flat = np.full((17, 7, 3), np.float32(1 / 3), np.float32)
        padded = kernels.likelihoodData(np.concatenate((G["data"], flat)))
        pp = np.concatenate((P, np.full((17, 3), 0.4)))
        for fold, tiled in product((False, True), (False, True)):
            with (
                self.subTest(fold=fold, tiled=tiled),
                patch.object(defaults, "EM_TILED_MIN_SAMPLES", 0 if tiled else 10**9),
            ):
                out = []
                for X, p in ((G, P), (padded, pp)):
                    X = kernels.foldView(X, 1, 4, 1881) if fold else X
                    po, qo, t = np.empty_like(p), np.empty_like(Q), np.zeros_like(Q)
                    kernels.accelP(X, p, po, Q, t)
                    kernels.accelQ(Q, qo, t)
                    out.append((po, qo))
                np.testing.assert_allclose(out[0][0], out[1][0][:11], atol=2e-13, rtol=0)
                np.testing.assert_allclose(out[0][1], out[1][1], atol=2e-13, rtol=0)
                np.testing.assert_array_equal(out[1][0][11:], pp[11:])

    def test_likelihood_supervised_initialization_matches_groupwise_em(self):
        _, G, _, _ = makeLikelihoodFixture(M=17, N=11, K=4)
        y = np.array([1, 2, 3, 1, 0, 2, 3, 1, 0, 2, 3], dtype=np.uint8)
        G["data"][0] = np.float32(1 / 3)
        G["data"][1, y == 1] = np.float32(1 / 3)
        G["data"][1, y == 2] = (0.332, 0.333, 0.335)
        rng = np.random.default_rng(93)
        P = rng.random((17, 4))
        expected = P.copy()
        for j in range(P.shape[0]):
            info = np.ptp(G["data"][j], axis=1) != 0
            group = (y[:, None] == np.arange(1, P.shape[1] + 1)) & info[:, None]
            n = group.sum(axis=0)
            p = np.where(n > 0, 0.3, np.clip(expected[j], 1e-5, 1.0 - 1e-5))
            l0, l1, l2 = G["data"][j].astype(float).T[:, :, None]
            for _ in range(20):
                u = 1.0 - p
                w0, w1, w2 = l0 * u * u, 2.0 * l1 * p * u, l2 * p * p
                dose = (w1 + 2.0 * w2) / np.maximum(w0 + w1 + w2, 1e-300)
                p1 = np.divide((dose * group).sum(axis=0), 2 * n, out=p.copy(), where=n > 0)
                np.clip(p1, 1e-5, 1.0 - 1e-5, out=p1)
                d = np.max(np.abs(p1 - p))
                p = p1

                # All represented groups share the row's stopping check
                if d <= 1e-8:
                    break
            expected[j] = p
        kernels.initP(G, P, y)
        np.testing.assert_allclose(P, expected, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(P[0], expected[0])

    def test_likelihood_scalar_qn_preserves_the_accepted_state(self):
        rng = np.random.default_rng(17)
        P = rng.uniform(0.1, 0.9, (40, 3))
        P1 = rng.uniform(0.1, 0.9, P.shape)
        P2 = rng.uniform(0.1, 0.9, P.shape)
        Q = rng.dirichlet(np.ones(3), 20)
        Q1 = rng.dirichlet(np.ones(3), 20)
        Q2 = rng.dirichlet(np.ones(3), 20)
        p0, q0 = P.copy(), Q.copy()
        p_exp, q_exp = P.copy(), Q.copy()
        kernels.jumpP(p_exp, P1, P2)
        kernels.jumpQ(q_exp, Q1, Q2)
        p_obs, q_obs = P1.copy(), Q1.copy()
        kernels.extrapolateP(P, p_obs, P2)
        kernels.extrapolateQ(Q, q_obs, Q2)
        np.testing.assert_array_equal(P, p0)
        np.testing.assert_array_equal(Q, q0)
        np.testing.assert_allclose(p_obs, p_exp, atol=1e-15, rtol=0)
        np.testing.assert_allclose(q_obs, q_exp, atol=1e-15, rtol=0)

    def test_likelihood_scalar_qn_roundoff_uses_base_maps(self):
        G = packGenotypes(np.zeros((2, 3), dtype=np.uint8))
        p = np.full((2, 2), 0.5)
        q = np.full((3, 2), 0.5)
        p1, p2 = np.empty_like(p), np.empty_like(p)
        q1, q2 = np.empty_like(q), np.empty_like(q)
        T = np.zeros_like(q)
        L = -100.0
        tiny = np.nextafter(L, np.inf)

        with (
            patch.object(kernels, "accelP"),
            patch.object(kernels, "accelQ"),
            patch.object(kernels, "extrapolateP"),
            patch.object(kernels, "extrapolateQ"),
        ):
            score = MagicMock(side_effect=(tiny, L + 1.0))
            val, first = functions._emCandidate(G, p, q, p1, p2, q1, q2, T, score, L, None)
        self.assertFalse(first)
        self.assertEqual(val, L + 1.0)

        with (
            patch.object(kernels, "stepQ"),
            patch.object(kernels, "accelQ"),
            patch.object(kernels, "extrapolateQ"),
        ):
            score = MagicMock(side_effect=(tiny, L + 1.0))
            val, first = functions._emCandidate(G, p, q, None, None, q1, q2, T, score, L, None)
        self.assertFalse(first)
        self.assertEqual(val, L + 1.0)

    def test_likelihood_sqp_step_backtracks_monotonically(self):
        ### Form one deliberately excessive proposal
        def step(D, p, q, p_out, q_out):
            p_out.fill(1.0)
            q_out[:] = q

        ### Score one quadratic test objective
        def likelihood(D, p, q):
            return -float(np.sum((p - 0.3) ** 2))

        p = np.zeros((1, 1))
        q = np.ones((1, 1))
        p1, p2 = np.empty_like(p), np.empty_like(p)
        q1, q2 = np.empty_like(q), np.empty_like(q)
        D = {"cp": np, "sqp": step, "likelihood": likelihood}
        with patch.object(gpu, "_auxKernels", new=cudaAux):
            val, first = _likelihoodBacktrackProposal(D, p, q, p1, p2, q1, q2, -0.09, False, 0.0)
        self.assertFalse(first)
        np.testing.assert_array_equal(p2, [[0.5]])
        np.testing.assert_allclose(val, -0.04)

    def test_likelihood_resident_pair_orders_independent_streams(self):
        log = []

        ### Make one fake CUDA stream
        def stream(name):
            x = MagicMock()
            x.name = name
            x.wait_event.side_effect = lambda event: log.append((name, "wait", event.name))
            x.__enter__.side_effect = lambda: log.append((name, "enter"))
            x.__exit__.side_effect = lambda *_: log.append((name, "exit"))
            return x

        ### Make one fake CUDA event
        def event(name):
            return SimpleNamespace(name=name, record=lambda x: log.append((name, "record", x.name)))

        cur, q_stream = stream("current"), stream("q")
        cp = SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: cur))

        ### Record one fake P-kernel launch
        def p_fn(grid, block, args, shared_mem):
            log.append(("p", grid, block, args, shared_mem))

        ### Record one fake Q-kernel launch
        def q_fn(grid, block, args, shared_mem):
            log.append(("q", grid, block, args, shared_mem))

        D = {
            "cp": cp,
            "M": 11,
            "N": 7,
            "G": "gl",
            "dims": (11, 7),
            "block": 32,
            "p_map": p_fn,
            "q_map": q_fn,
            "p_mem": 64,
            "q_mem": 32,
            "q_stream": q_stream,
            "map_ready": event("ready"),
            "q_done": event("done"),
        }
        gpu._residentEmMap(D, "p", "q", "po", "qo")
        self.assertEqual(
            log,
            [
                ("ready", "record", "current"),
                ("q", "wait", "ready"),
                ("q", "enter"),
                ("q", (7,), (32,), ("gl", 11, 7, "p", "q", "qo"), 32),
                ("done", "record", "q"),
                ("q", "exit"),
                ("p", (11,), (32,), ("gl", 11, 7, "p", "q", "po"), 64),
                ("current", "wait", "done"),
            ],
        )

    def test_likelihood_resident_backend_compiles_exact_rescue_kernels(self):
        _, G, P, Q = makeLikelihoodFixture(M=12, N=5)
        cuda = SimpleNamespace(
            Stream=lambda **_kwargs: MagicMock(),
            Event=lambda **_kwargs: MagicMock(),
            runtime=SimpleNamespace(deviceSynchronize=lambda: None),
        )
        cp = SimpleNamespace(asarray=np.asarray, empty=cudaEmpty, float64=np.float64, cuda=cuda)
        compiled = {}

        ### Record one requested likelihood-kernel set
        def compileKernels(_cp, _K, _block, names, **_kwargs):
            compiled.update({name: MagicMock() for name in names})
            return compiled, 0.0

        with patch.object(gpu, "_compileKernels", side_effect=compileKernels):
            D = gpu._likelihoodResidentBackend(cp, np, G, P, Q)
        self.assertIs(D["p_map"], compiled["update_p_likelihood"])
        self.assertIs(D["q_map"], compiled["update_q_likelihood"])
        self.assertTrue(all(key not in D for key in ("p_map32", "q_map32", "batch_map")))
        self.assertNotIn("update_p_likelihood_fp32", compiled)
        self.assertNotIn("update_q_likelihood_fp32", compiled)

    def test_likelihood_projection_backend_compiles_only_q_kernels(self):
        _, G, P, Q = makeLikelihoodFixture(M=12, N=5)
        cuda = SimpleNamespace(runtime=SimpleNamespace(deviceSynchronize=lambda: None))
        cp = SimpleNamespace(asarray=np.asarray, empty=cudaEmpty, float64=np.float64, cuda=cuda)
        requested = []

        ### Record one requested likelihood-kernel set
        def compileKernels(_cp, _K, _block, names, **_kwargs):
            requested.extend(names)
            return {name: MagicMock() for name in names}, 0.0

        with patch.object(gpu, "_compileKernels", side_effect=compileKernels):
            D = gpu._likelihoodResidentBackend(cp, np, G, P, Q, fixed=True)
        self.assertIn("update_q_likelihood", requested)
        self.assertIn("sqp_q_likelihood", requested)
        self.assertNotIn("update_q_likelihood_fp32", requested)
        self.assertNotIn("update_p_likelihood", requested)
        self.assertNotIn("sqp_p_likelihood", requested)
        self.assertNotIn("update_p_likelihood_fp32", requested)
        self.assertTrue("map" not in D and "sqp" not in D)
        self.assertNotIn("batch_map", D)
        self.assertTrue("q_stream" not in D and "p_mem" not in D)

    def test_likelihood_resident_backend_attaches_fold_mask(self):
        _, G, P, Q = makeLikelihoodFixture(M=12, N=5)
        G = kernels.foldView(G, 1, 3, 71)
        cuda = SimpleNamespace(
            Stream=lambda **_kwargs: MagicMock(),
            Event=lambda **_kwargs: MagicMock(),
            runtime=SimpleNamespace(deviceSynchronize=lambda: None),
        )
        cp = SimpleNamespace(asarray=np.asarray, empty=cudaEmpty, float64=np.float64, cuda=cuda)
        compiled = {}

        ### Record one requested likelihood-kernel set
        def compileKernels(_cp, _K, _block, names, **_kwargs):
            compiled.update({name: MagicMock() for name in names})
            return compiled, 0.0

        with patch.object(gpu, "_compileKernels", side_effect=compileKernels):
            D = gpu._likelihoodResidentBackend(cp, np, G, P, Q)
        self.assertIs(D["fold_mask"], compiled["mask_likelihood_fold"])
        self.assertIs(D["fold_deviance"], compiled["deviance_fold_likelihood"])
        self.assertEqual(D["fold_mask"].call_count, 1)

    def test_likelihood_cuda_fold_deviance_matches_cpu_when_available(self):
        cp = loadCupy()
        _, G, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
        fold, folds, seed = 2, 5, 1881
        X = kernels.foldView(G, fold, folds, seed)
        D = gpu._likelihoodResidentBackend(cp, np, X, P, Q)
        nrm_ref = np.empty(G["samples"])
        shared.countLikelihoodFold(G["data"], nrm_ref, fold, folds, seed)
        np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(D)), nrm_ref)
        got = gpu._foldDeviance(D, D["P"], D["Q"])
        expected = kernels.devianceFold(G, P, Q, fold, folds, seed)
        np.testing.assert_allclose(got, expected, atol=1e-10, rtol=1e-10)

        D = gpu._likelihoodStreamedBackend(
            cp, np, X, P, Q, max_bytes=7 * G["samples"] * 12, prefetch=False
        )
        np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(D)), nrm_ref)
        got = gpu._foldDeviance(D, D["P"], D["Q"])
        np.testing.assert_allclose(got, expected, atol=1e-10, rtol=1e-10)
        cp.get_default_memory_pool().free_all_blocks()

    def test_likelihood_cuda_fold_counts_require_training_support_when_available(self):
        cp = loadCupy()
        flat = np.float32(1.0 / 3.0)
        L = np.full((12, 3, 3), flat, dtype=np.float32)
        L[0, 0] = (0.8, 0.1, 0.1)
        L[-1, 1] = (0.8, 0.1, 0.1)
        L[0, 2] = (0.8, 0.1, 0.1)
        G = kernels.likelihoodData(L)
        P = np.tile((0.2, 0.5, 0.8), (12, 1))
        Q = np.full((3, 3), 1.0 / 3.0)
        expected = np.empty(3)
        fold = seed = None
        for s in range(1, 100):
            shared.countLikelihoodFold(L, expected, 0, 2, s)
            if expected[0] == 0.0 and expected[1] > 0.0 and expected[2] > 0.0:
                fold, seed = 0, s
                break
        self.assertIsNot(fold, None)
        X = kernels.foldView(G, fold, 2, seed)

        resident = gpu._likelihoodResidentBackend(cp, np, X, P, Q)
        np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(resident)), expected)

        streamed = gpu._likelihoodStreamedBackend(
            cp, np, X, P, Q, max_bytes=3 * G["samples"] * 12, prefetch=False
        )
        self.assertEqual(streamed["chunk"], 3)
        np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(streamed)), expected)
        cp.get_default_memory_pool().free_all_blocks()

    def test_likelihood_cuda_cv_memory_plan_includes_sample_counts(self):
        _, G, P, Q = makeLikelihoodFixture(M=3, N=100, K=2)
        G = kernels.foldView(G, 0, 2, 7)
        total = 10 << 30
        reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
        base = G["data"].nbytes + 8 * (P.size + Q.size) + 8 * (P.shape[0] + Q.shape[0]) + (64 << 20)
        free = reserve + base + 16 * P.shape[0] - 1
        pool = SimpleNamespace(free_all_blocks=MagicMock())
        cp = SimpleNamespace(
            cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (free, total))),
            get_default_memory_pool=lambda: pool,
        )
        with (
            patch.object(gpu, "_optimizerBytes", return_value=0),
            patch.object(gpu, "_supervisionBytes", return_value=0),
            patch.object(gpu, "_likelihoodResidentBackend") as resident,
            patch.object(gpu, "_streamedRetry", return_value="streamed") as streamed,
        ):
            out = gpu._selectBackend(cp, np, G, P, Q, {}, gl=True)
        self.assertEqual(out, "streamed")
        resident.assert_not_called()
        streamed.assert_called_once()

    def test_likelihood_cuda_large_frequency_matches_cpu_when_available(self):
        cp = loadCupy()
        N = 1_000_003
        L = np.empty((1, N, 3), dtype=np.float32)
        L[..., 0] = 0.05
        L[..., 1] = 0.70
        L[..., 2] = 0.25
        expected = np.empty(1, dtype=np.float32)
        shared.estimateLikelihoodFreq(L, expected)

        block, _, _ = gpu._kernelConfiguration(3)
        kern = gpu._auxKernels(cp)
        dev = cp.asarray(L)
        actual = cp.empty(1, dtype=cp.float32)
        kern["estimate_likelihood_freq"]((1,), (block,), (dev, np.int32(1), np.int32(N), actual))
        np.testing.assert_allclose(cp.asnumpy(actual), expected, atol=2e-7, rtol=0.0)
        cp.get_default_memory_pool().free_all_blocks()

    def test_cuda_supervision_dispatch_preserves_unlabelled_rows(self):
        D = {"np": np, "cp": np, "K": 3}
        y = np.array([1, 0, 3, 2], dtype=np.uint8)
        q = np.full((4, 3), 1.0 / 3.0)
        gpu._prepareSupervision(D, y)
        with patch.object(gpu, "_auxKernels", new=cudaAux):
            gpu._superQ(D, q)
        expected = np.random.default_rng(1).random((4, 3))
        kernels.initQ(expected, y)
        np.testing.assert_array_equal(q[y > 0], expected[y > 0])
        np.testing.assert_array_equal(q[1], np.full(3, 1.0 / 3.0))

    def test_likelihood_cuda_high_k_sqp_map_matches_cpu_when_available(self):
        cp = loadCupy()
        _, G, P, Q = makeLikelihoodFixture(M=96, N=48, K=8)
        S = functions.sqpState(P, Q, 96, 48)
        p_ref, q_ref = np.empty_like(P), np.empty_like(Q)
        functions.sqpMap(G, P, Q, p_ref, q_ref, S)

        D = gpu._likelihoodResidentBackend(cp, np, G, P, Q)
        p_out, q_out = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
        D["sqp"](D, D["P"], D["Q"], p_out, q_out)
        np.testing.assert_allclose(cp.asnumpy(p_out), p_ref, atol=2e-10, rtol=2e-10)
        np.testing.assert_allclose(cp.asnumpy(q_out), q_ref, atol=2e-10, rtol=2e-10)
        cp.get_default_memory_pool().free_all_blocks()

    def test_likelihood_cuda_high_k_run_is_monotone_when_available(self):
        cp = loadCupy()
        M, N, K = 48, 32, 9
        rng = np.random.default_rng(20260902)
        P = rng.uniform(0.1, 0.9, (M, K))
        Q = rng.dirichlet(np.ones(K), N)
        geno = rng.binomial(2, P @ Q.T).astype(np.uint8)
        L = np.full((M, N, 3), 0.01, dtype=np.float32)
        L[..., 0][geno == 0] = 0.98
        L[..., 1][geno == 1] = 0.98
        L[..., 2][geno == 2] = 0.98
        G = kernels.likelihoodData(L)
        L0 = kernels.loglike(G, P, Q)
        res = gpu.likelihoodRun(
            G,
            P,
            Q,
            np.full(N, 2.0 * M),
            None,
            {"iter": 3, "tole": 0.0, "check": 5, "quiet": True},
            L0=L0,
        )
        self.assertGreaterEqual(res["like"], L0)
        np.testing.assert_allclose(kernels.loglike(G, P, Q), res["like"], atol=1e-8, rtol=0.0)
        self.assertTrue(np.all((P >= 1e-05) & (P <= 1.0 - 1e-05)))
        self.assertTrue(np.all((Q >= 0.0) & (Q <= 1.0)))
        np.testing.assert_allclose(Q.sum(axis=1), 1.0, atol=1e-12, rtol=0)
        cp.get_default_memory_pool().free_all_blocks()

    def test_likelihood_p_map_retains_empty_training_row(self):
        L = np.array([[[0.8, 0.1, 0.1]]], dtype=np.float32)
        P = np.array([[0.2, 0.5, 0.8]])
        Q = np.array([[0.2, 0.3, 0.5]])
        out = np.empty_like(P)
        hess = np.empty((1, 3, 3))
        grad = np.empty_like(P)
        q_nrm = np.empty(1)
        folds, seed = 2, 1881
        fold = -1
        for f in range(folds):
            shared.countLikelihoodFold(L, q_nrm, f, folds, seed)
            if q_nrm[0] == 0.0:
                fold = f
                break
        self.assertGreaterEqual(fold, 0)
        cpuSqp(
            L,
            P,
            Q,
            out,
            hess,
            grad,
            q_side=False,
            gl=True,
            radius=0.25,
            fold=fold,
            folds=folds,
            seed=seed,
        )
        np.testing.assert_array_equal(out, P)

    def test_likelihood_fold_count_requires_informative_training_entry(self):
        flat = np.float32(1.0 / 3.0)
        L = np.full((5, 1, 3), flat, dtype=np.float32)
        L[0, 0] = (0.8, 0.1, 0.1)
        q_nrm = np.empty(1)
        seen = False
        for fold in range(2):
            shared.countLikelihoodFold(L, q_nrm, fold, 2, 1881)
            self.assertIn(q_nrm[0], (0.0, 2.0))
            seen |= q_nrm[0] == 0.0
        self.assertTrue(seen)

    def test_likelihood_projection_uses_blas_at_low_k(self):
        _, G, P, Q = makeLikelihoodFixture(M=31, N=19, K=3)
        q_out = np.empty_like(Q)
        S = functions.sqpState(P, Q, 31, Q.shape[0], fixed=True)
        with patch.object(functions.sqp, "updateBlas", wraps=functions.sqp.updateBlas) as update:
            functions.sqpMap(G, P, Q, None, q_out, S)
        self.assertEqual(update.call_count, 1)
        self.assertTrue(update.call_args.args[9])
        self.assertTrue(np.isfinite(q_out).all())
        np.testing.assert_allclose(q_out.sum(axis=1), 1.0, atol=1e-12, rtol=0)

    def test_likelihood_run_uses_blas_at_low_k(self):
        for N in (3, 64):
            _, G, P, Q = makeLikelihoodFixture(M=7, N=N, K=2)
            q_nrm = np.full(N, 2.0 * P.shape[0])
            with patch.object(
                functions.sqp, "updateBlas", wraps=functions.sqp.updateBlas
            ) as update:
                functions.likelihoodRun(
                    G, P, Q, q_nrm, None, {"iter": 1, "tole": 0.0, "check": 10, "quiet": True}
                )
            self.assertTrue(update.called)

    def test_beagle_cache_roundtrip(self):
        _, X, _, _ = makeLikelihoodFixture(M=12, N=5)
        L = X["data"]
        L3 = np.empty((12, 5, 3))
        L3[:] = L
        L3[0, 0] *= 1e-20
        with tempfile.TemporaryDirectory() as dr:
            beagle = Path(dr) / "tiny.beagle.gz"
            cache = Path(dr) / "tiny.gl.npy"
            writeBeagle(beagle, L3)
            open_gzip = gzip.open
            with patch.object(utils.gzip, "open", wraps=open_gzip) as opened:
                G, q_nrm, M, N, cached = utils.readBeagle(beagle, cache)
            self.assertFalse(cached)
            self.assertEqual(opened.call_count, 1)
            self.assertTrue(kernels.isLikelihood(G))
            self.assertEqual((M, N), (12, 5))
            np.testing.assert_array_equal(q_nrm, np.full(N, 2.0 * M))
            np.testing.assert_allclose(G["data"], L, atol=1e-7)
            with (
                patch.object(
                    utils.gzip,
                    "open",
                    side_effect=AssertionError("valid cache decompressed its source"),
                ),
                patch.object(
                    shared,
                    "validLikelihoods",
                    side_effect=AssertionError("authenticated cache rescanned its values"),
                ),
            ):
                _, _, _, _, cached = utils.readBeagle(beagle, cache)
            self.assertTrue(cached)
            with tempfile.TemporaryFile(mode="w+b") as meta:
                _, _, _, _, cached = utils.readBeagle(beagle, cache, meta)
                self.assertTrue(cached)
                self.assertEqual(meta.read(), b"")
                self.assertEqual(len(list(utils.variantRows(beagle=beagle))), M)

    def test_beagle_uncached_parse_is_single_pass(self):
        _, X, _, _ = makeLikelihoodFixture(M=12, N=5)
        L = X["data"]
        L3 = np.empty((12, 5, 3))
        L3[:] = L
        with tempfile.TemporaryDirectory() as dr:
            beagle = Path(dr) / "tiny.beagle.gz"
            writeBeagle(beagle, L3)
            open_gzip = gzip.open
            with patch.object(utils.gzip, "open", wraps=open_gzip) as opened:
                G, _, _, _, cached = utils.readBeagle(beagle)
            self.assertEqual(opened.call_count, 1)
            self.assertTrue(not cached and (not G.get("mapped", False)))
            np.testing.assert_allclose(G["data"], L, atol=1e-7)

            with patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 1):
                G, _, _, _, cached = utils.readBeagle(beagle)
            self.assertTrue(not cached and G["mapped"])
            self.assertIs(G["data"].base.filename, None)
            np.testing.assert_allclose(G["data"], L, atol=1e-7)

    def test_beagle_rejects_uniform_likelihood_only_sample(self):
        _, X, _, _ = makeLikelihoodFixture(M=12, N=5)
        L = np.empty((12, 5, 3), dtype=np.float32)
        L[:] = X["data"]
        L[:, 2] = np.float32(1.0 / 3.0)
        with tempfile.TemporaryDirectory() as dr:
            beagle = Path(dr) / "uniform.beagle.gz"
            writeBeagle(beagle, L)
            with self.assertRaisesRegex(ValueError, "no informative genotype likelihoods"):
                utils.readBeagle(beagle)

    def test_beagle_cache_is_opt_in_from_cli(self):
        _, X, _, _ = makeLikelihoodFixture(M=12, N=5)
        L = X["data"]
        L3 = np.empty((12, 5, 3))
        L3[:] = L
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle = root / "tiny.beagle.gz"
            writeBeagle(beagle, L3)

            out = root / "memory"
            args = parser.parse_args(
                [
                    "--beagle",
                    str(beagle),
                    "--K",
                    "3",
                    "--iter",
                    "1",
                    "--no-freqs",
                    "--out",
                    str(out),
                ]
            )
            console = StringIO()
            with redirect_stdout(console):
                app.main(args)
            text = console.getvalue()
            self.assertIn("Unsupervised mode\nK=3, seed=42, threads=1, device=CPU", text)
            self.assertNotIn("\nDevice:", text)
            self.assertNotIn("(1)\tLog-like:", text)
            log = Path(f"{out}.K3.s42.log").read_text()
            self.assertIn("\tOptimizer: Bounded SQP/ZAL | Q and P | EM/QN rescue\n", log)
            self.assertFalse(Path(f"{out}.gl.npy").exists())
            self.assertFalse(Path(f"{out}.gl.npy.json").exists())

            saved = root / "cached"
            args = parser.parse_args(
                [
                    "--beagle",
                    str(beagle),
                    "--K",
                    "3",
                    "--iter",
                    "1",
                    "--no-freqs",
                    "--save-gl-cache",
                    "--out",
                    str(saved),
                ]
            )
            with redirect_stdout(StringIO()):
                app.main(args)
            self.assertTrue(Path(f"{saved}.gl.npy").is_file())
            self.assertTrue(Path(f"{saved}.gl.npy.json").is_file())

    def test_beagle_supervised_and_projection_cli_modes(self):
        _, X, P, _ = makeLikelihoodFixture(M=18, N=6, K=3)
        L = X["data"]
        L3 = np.empty((18, 6, 3))
        L3[:] = L
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle = root / "tiny.beagle.gz"
            pth = root / "reference.P"
            yth = root / "reference.pop"
            writeBeagle(beagle, L3)
            utils.saveP(pth, P, rows=utils.variantRows(beagle=beagle))
            np.savetxt(yth, [1, 2, 3, 0, 0, 0], fmt="%d")
            for name, option in (
                ("Projection", ("--projection", str(pth))),
                ("Supervised", ("--supervised", str(yth))),
            ):
                out = root / name.lower()
                args = parser.parse_args(
                    [
                        "--beagle",
                        str(beagle),
                        "--K",
                        "3",
                        "--iter",
                        "1",
                        "--no-freqs",
                        "--write-info",
                        "--out",
                        str(out),
                        *option,
                    ]
                )
                console = StringIO()
                with redirect_stdout(console):
                    app.main(args)
                self.assertIn(f"{name} mode", console.getvalue())
                log = Path(f"{out}.K3.s42.log").read_text()
                target = "Q" if name == "Projection" else "Q and P"
                self.assertIn(f"\tOptimizer: Bounded SQP/ZAL | {target} | EM/QN rescue\n", log)
                qth = Path(f"{out}.K3.s42.Q")
                self.assertEqual(qth.read_text().splitlines()[0], "FID\tIID\tPOP1\tPOP2\tPOP3")

    def test_likelihood_optimizer_is_monotone(self):
        _, G, _, _ = makeLikelihoodFixture()
        rng = np.random.default_rng(9)
        P, Q = utils.initializeUnsupervised(G, 3, rng)
        L0 = kernels.loglike(G, P, Q)
        q_nrm = np.full(Q.shape[0], 2.0 * P.shape[0])
        res = functions.likelihoodRun(G, P, Q, q_nrm, None, {"iter": 4, "tole": 0.0, "check": 10})
        self.assertGreaterEqual(res["like"], L0)
        self.assertTrue(np.all((P >= 1e-05) & (P <= 1.0 - 1e-05)))
        np.testing.assert_allclose(Q.sum(axis=1), 1.0, atol=1e-12, rtol=0)

    def test_likelihood_sqp_path_keeps_scalar_workspace_lazy(self):
        _, G, P, Q = makeLikelihoodFixture(M=12, N=7, K=2)
        q_nrm = np.full(Q.shape[0], 2.0 * P.shape[0])

        ### Return one accepted curvature proposal without scalar storage
        def candidate(_G, p, q, p1, _p2, q1, _q2, _S, _like, L, _y, _fixed):
            p1[:] = p
            q1[:] = q
            return L + 1.0, True

        with (
            patch.object(functions, "_likelihoodSqpCandidate", side_effect=candidate),
            patch.object(functions.np, "zeros_like", side_effect=AssertionError("eager workspace")),
        ):
            res = functions.likelihoodRun(
                G, P, Q, q_nrm, None, {"iter": 1, "tole": 0.0, "check": 5, "quiet": True}, L0=0.0
            )
        self.assertEqual(res["like"], 1.0)

    def test_likelihood_sqp_stall_uses_scalar_fallback(self):
        M, N = 20, 4
        L = np.zeros((M, N, 3), dtype=np.float32)
        L[..., 0] = 0.5
        L[..., 2] = 0.5
        G = kernels.likelihoodData(L)
        P = np.tile([0.1, 0.4], (M, 1))
        Q = np.tile([0.8, 0.2], (N, 1))
        p_ref = P.copy()
        before = kernels.loglike(G, P, Q)
        res = functions.likelihoodRun(
            G,
            P,
            Q,
            np.full(N, 2.0 * M),
            None,
            {"iter": 10, "tole": 0.0, "check": 20, "quiet": True},
            L0=before,
            fixed=True,
        )
        np.testing.assert_array_equal(P, p_ref)
        self.assertGreaterEqual(res["like"], before + 1.0)
        np.testing.assert_allclose(Q.sum(axis=1), 1.0, atol=1e-12, rtol=0)

    def test_likelihood_optimizer_validates_parameter_boundaries(self):
        _, G, P, Q = makeLikelihoodFixture(M=12, N=7, K=2)
        run = {"iter": 1, "tole": 0.0, "check": 10, "quiet": True}
        q_nrm = np.full(7, 24.0)
        bad_storage = dict(G, samples=8)
        bad_fold = dict(G, fold=0, folds=0, fold_seed=1)
        states = (
            (bad_storage, P.copy(), Q.copy(), q_nrm),
            (bad_fold, P.copy(), Q.copy(), q_nrm),
            (G, P.copy(), Q[:-1].copy(), q_nrm),
            (G, P.copy(), Q.copy(), np.full(7, np.nan)),
        )
        for data, p, q, nrm in states:
            try:
                functions.likelihoodRun(data, p, q, nrm, None, run)
            except ValueError:
                pass
            else:
                raise AssertionError("Likelihood optimizer accepted a malformed state")

    def test_cpu_likelihood_modes_start_directly_with_sqp(self):
        _, G, P, Q = makeLikelihoodFixture(M=2_501, N=13, K=3)
        run = {"iter": 3, "tole": 0.0, "check": 10, "quiet": True, "m_chunk": 127, "n_chunk": 5}
        for fold in (False, True):
            X, nrm = kernels.maskFold(G, 1, 4, 81) if fold else (G, np.full(13, 5_002.0))
            for mode in ("unsupervised", "supervised", "projection"):
                with self.subTest(fold=fold, mode=mode):
                    y = np.zeros(13, dtype=np.uint8) if mode == "supervised" else None
                    p, q = P.copy(), Q.copy()
                    if y is not None:
                        y[:3] = (1, 2, 3)
                        kernels.superQ(q, y)
                    p0, q0 = p.copy(), q.copy()
                    a, b = p.copy(), q.copy()
                    fixed = mode == "projection"
                    before = kernels.loglike(X, p, q)
                    ref = functions.likelihoodRun(X, a, b, nrm, y, run, fixed=fixed)
                    with patch.object(
                        functions,
                        "_likelihoodSqpCandidate",
                        wraps=functions._likelihoodSqpCandidate,
                    ) as step:
                        res = functions.hybridRun(X, p, q, nrm, y, run, fixed=fixed)
                    self.assertGreater(step.call_count, 0)
                    for key in ("iter", "conv", "status"):
                        self.assertEqual(res[key], ref[key])

                    # Parallel score reductions may differ in their last few bits
                    self.assertAlmostEqual(
                        res["like"], ref["like"], delta=8 * abs(np.spacing(ref["like"]))
                    )
                    np.testing.assert_array_equal(p, a)
                    np.testing.assert_array_equal(q, b)
                    self.assertGreaterEqual(res["like"], before)
                    np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-12, rtol=0)
                    if fixed:
                        np.testing.assert_array_equal(p, p0)
                    if y is not None:
                        np.testing.assert_array_equal(q[y > 0], q0[y > 0])

    def test_likelihood_projection_is_fixed_and_monotone(self):
        _, G, P, _ = makeLikelihoodFixture(M=60, N=18, K=3)
        rng = np.random.default_rng(91)
        Q = rng.dirichlet(np.ones(3), 18)
        p0 = P.copy()
        L0 = kernels.loglike(G, P, Q)
        q_nrm = np.full(18, 2.0 * 60)
        res = functions.hybridRun(
            G, P, Q, q_nrm, None, {"iter": 4, "tole": 0.0, "check": 10, "quiet": True}, fixed=True
        )
        np.testing.assert_array_equal(P, p0)
        np.testing.assert_allclose(Q.sum(axis=1), 1.0, atol=1e-12, rtol=0)
        self.assertGreaterEqual(res["like"], L0)

    def test_likelihood_supervision_preserves_reference_rows(self):
        _, G, _, _ = makeLikelihoodFixture(M=60, N=18, K=3)
        rng = np.random.default_rng(92)
        y = np.zeros(18, dtype=np.uint8)
        y[:9] = np.repeat(np.arange(1, 4, dtype=np.uint8), 3)
        P = rng.random((60, 3))
        Q = rng.random((18, 3))
        P[:, np.unique(y[y > 0]) - 1] = 0.0
        kernels.initP(G, P, y)
        kernels.initQ(Q, y)
        expected = Q[:9].copy()
        L0 = kernels.loglike(G, P, Q)
        q_nrm = np.full(18, 2.0 * 60)
        res = functions.likelihoodRun(
            G, P, Q, q_nrm, y, {"iter": 4, "tole": 0.0, "check": 10, "quiet": True}
        )
        np.testing.assert_array_equal(Q[:9], expected)
        np.testing.assert_allclose(Q.sum(axis=1), 1.0, atol=1e-12, rtol=0)
        self.assertTrue(np.all(np.isfinite(P)))
        self.assertGreaterEqual(res["like"], L0)

    def test_likelihood_fold_mask_and_score_are_exact(self):
        _, G, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
        folds, seed = 5, 1881
        dev, count = 0.0, 0
        for fold in range(folds):
            X, q_nrm = kernels.maskFold(G, fold, folds, seed)
            self.assertIs(X["data"], G["data"])
            self.assertTrue(kernels.isFoldMasked(X))
            self.assertTrue(np.all(q_nrm > 0.0))
            val, n = kernels.devianceFold(G, P, Q, fold, folds, seed)
            dev += val
            count += n
        np.testing.assert_allclose(dev, -kernels.loglike(G, P, Q), atol=1e-10)
        self.assertEqual(count, 31 * 13)

    def test_likelihood_cross_validation_runs(self):
        _, G, _, _ = makeLikelihoodFixture(M=36, N=15, K=2)
        run = {"cv": 3, "iter": 2, "tole": 0.0, "check": 10, "quiet": True, "gpu": False}
        with redirect_stdout(StringIO()):
            res = app.cvRun(G, None, None, None, 2, np.random.default_rng(93), run)
        self.assertEqual(res["metric"], "negative log-likelihood")
        self.assertTrue(np.isfinite(res["avg"]))
        self.assertTrue(np.isfinite(res["std"]))

    def test_likelihood_gpu_cv_uses_lazy_fold_backends(self):
        _, G, P, Q = makeLikelihoodFixture(M=36, N=15, K=2)
        q_nrm = np.full(Q.shape[0], 2.0 * P.shape[0])
        seen = []

        ### Inspect one warm-started lazy fold passed to CUDA
        def fit(X, p, q, nrm, y, run, L0=None, fixed=False):
            self.assertTrue(kernels.isFoldMasked(X))
            self.assertIs(nrm, q_nrm)
            self.assertTrue(y is None and L0 is None and fixed is False)
            self.assertTrue(run["gpu"] and run["host_fold_nrm"] is False)
            seen.append((X["fold"], p.copy(), q.copy()))
            return {"like": 0.0, "iter": 0, "conv": True, "cv_dev": 1.0, "cv_count": 2}

        run = {"cv": 3, "iter": 2, "tole": 0.0, "check": 10, "gpu": True}
        with (
            patch.object(gpu, "likelihoodRun", side_effect=fit),
            patch.object(
                kernels, "maskFold", side_effect=AssertionError("Fold materialized on CPU")
            ),
            patch.object(kernels, "devianceFold", side_effect=AssertionError("Fold scored on CPU")),
            redirect_stdout(StringIO()),
        ):
            res = app.cvRun(G, P, Q, q_nrm, 2, np.random.default_rng(93), run)
        self.assertEqual([x[0] for x in seen], [0, 1, 2])
        self.assertEqual(len({id(x[1]) for x in seen}), 3)
        self.assertEqual(len({id(x[2]) for x in seen}), 3)
        self.assertEqual(res["avg"], 0.5)

    def test_likelihood_gpu_cv_runs_when_available(self):
        cp = loadCupy()
        _, G, P, Q = makeLikelihoodFixture(M=24, N=12, K=2)
        q_nrm = np.full(Q.shape[0], 2.0 * P.shape[0])
        run = {"cv": 2, "iter": 1, "tole": 0.0, "check": 10, "quiet": True, "gpu": True}
        with redirect_stdout(StringIO()):
            res = app.cvRun(G, P, Q, q_nrm, 2, np.random.default_rng(93), run)
        self.assertEqual(res["metric"], "negative log-likelihood")
        self.assertTrue(np.isfinite(res["avg"]))
        self.assertTrue(np.isfinite(res["std"]))
        cp.get_default_memory_pool().free_all_blocks()

    def test_likelihood_convergence_uses_a_mean_window(self):
        _, G, P, Q = makeLikelihoodFixture(M=20, N=10)
        q_nrm = np.full(Q.shape[0], 2.0 * P.shape[0])
        gain = iter([0.01] + [1.0] * 10)

        ### Return one controlled improving proposal
        def candidate(G, P, Q, P1, P2, Q1, Q2, S, like, L, _y, _fixed):
            P1[:] = P
            Q1[:] = Q
            return L + next(gain), True

        nrm = np.sum(q_nrm) / 2.0
        with (
            patch.object(kernels, "loglike", return_value=0.0),
            patch.object(functions, "_likelihoodSqpCandidate", side_effect=candidate),
        ):
            res = functions.likelihoodRun(
                G, P, Q, q_nrm, None, {"iter": 11, "tole": 0.1 / nrm, "check": 20}
            )
        self.assertEqual(res["iter"], 11)
        self.assertFalse(res["conv"])

    def test_likelihood_progress_reports_per_checkpoint_time(self):
        _, G, P, Q = makeLikelihoodFixture(M=20, N=10)
        q_nrm = np.full(Q.shape[0], 2.0 * P.shape[0])

        ### Return one controlled improving likelihood proposal
        def candidate(_G, p, q, p1, _p2, q1, _q2, _S, _like, L, _y, _fixed):
            p1[:] = p
            q1[:] = q
            return L + 1.0, True

        calls = []
        with (
            patch.object(functions, "_likelihoodSqpCandidate", side_effect=candidate),
            patch.object(functions, "time", side_effect=(0.0, 5.0, 11.0, 12.0)),
            patch.object(functions, "printProgress", side_effect=lambda *x: calls.append(x)),
            redirect_stdout(StringIO()),
        ):
            functions.likelihoodRun(
                G, P, Q, q_nrm, None, {"iter": 10, "tole": 0.0, "check": 5}, L0=0.0
            )
        self.assertEqual([x[0] for x in calls], [5, 10])
        self.assertEqual([x[2] for x in calls], [5.0, 6.0])

    def test_cli_selects_one_input_backend(self):
        parser = buildParser()
        args = parser.parse_args(["--beagle", "x.beagle.gz", "-k", "3"])
        self.assertEqual(args.beagle, "x.beagle.gz")
        self.assertIs(args.bfile, None)
        self.assertIs(args.gl_cache, None)
        self.assertFalse(args.save_gl_cache)
        args = parser.parse_args(["--beagle", "x.beagle.gz", "-k", "3", "--save-gl-cache"])
        self.assertTrue(args.save_gl_cache)

    def test_cli_accepts_all_likelihood_modes(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            beagle = Path(dr) / "x.beagle.gz"
            pth = Path(dr) / "p.txt"
            yth = Path(dr) / "y.txt"
            beagle.touch()
            pth.touch()
            yth.touch()
            for option in (("--projection", str(pth)), ("--supervised", str(yth)), ("--cv", "3")):
                args = parser.parse_args(["--beagle", str(beagle), "-k", "3", *option])
                app._validateArgs(args)
                args.gpu = True
                app._validateArgs(args)

    def test_cli_preflight_rejects_invalid_controls(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            beagle = Path(dr) / "x.beagle.gz"
            beagle.touch()
            missing = Path(dr) / "missing.P"
            args = parser.parse_args(
                ["--beagle", str(beagle), "-k", "3", "--projection", str(missing)]
            )
            try:
                app._validateArgs(args)
            except FileNotFoundError as err:
                self.assertIn(str(missing), str(err))
            else:
                raise AssertionError("Expected missing projection validation failure")

            for option in (("--tole", "nan"), ("--cv-tole", "inf"), ("--seed", str(1 << 63))):
                args = parser.parse_args(["--beagle", str(beagle), "-k", "3", *option])
                try:
                    app._validateArgs(args)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"Expected validation failure for {option[0]}")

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
            po, qo = np.empty_like(p), np.empty_like(Q)
            functions.sqpMap(data, p, Q, po, qo, S)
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
                if fold is not None:
                    np.testing.assert_array_equal(nrmp, nrm)

                def candidate(data, p, q, p1, p2, q1, q2, state, like, score, *args):
                    np.copyto(p1, p)
                    np.copyto(q1, q)
                    return score + 0.01, True

                run = {"iter": 10, "tole": 1e-4, "check": 100, "quiet": True}
                with patch.object(functions, "_likelihoodSqpCandidate", side_effect=candidate):
                    res0 = functions.likelihoodRun(x, P.copy(), Q.copy(), nrm, None, run, L0=0.0)
                    res1 = functions.likelihoodRun(
                        xp, p_pad.copy(), Q.copy(), nrmp, None, run, L0=0.0
                    )
                self.assertFalse(res0["conv"])
                self.assertEqual(res0["status"], res1["status"])
                self.assertEqual(res1["status"], "iteration limit")

    def test_cuda_triplets_resident_and_streamed_match_original_when_available(self):
        cp = loadCupy()
        M, N = 43, 137
        ks = (1, 2, 3, 4, 5, 8, 16, 17, 18, 31, 32, 33, 64, 128)
        for K, folded, mode in product(ks, (False, True), ("resident", "streamed")):
            with self.subTest(K=K, folded=folded, mode=mode):
                _, G, P, Q = makeLikelihoodFixture(M=M, N=N, K=K)
                P[0], P[4] = 1e-5, 1.0 - 1e-5
                P[5] = np.where(np.arange(K) % 2, 1e-5, 1.0 - 1e-5)
                Q[:K] = 1e-5
                Q[np.arange(K), np.arange(K)] = 1.0 - (K - 1) * 1e-5
                Q /= Q.sum(axis=1, keepdims=True)
                flat = np.float32(1 / 3)
                G["data"][0, :4] = [[0.6, 0.4, 1e-20], [0, 0, 1], [1, 0, 0], [flat] * 3]
                G["data"][1:4], G["data"][:, 4] = flat, flat
                G["data"][:, 5] = flat
                G["data"][4, 5, 1] = np.nextafter(flat, np.float32(1))
                X = kernels.foldView(G, 1, 3, 8443) if folded else G
                nrm = np.full(N, 2.0 * M)
                L_ref = kernels.loglike(X, P, Q)
                n_ref = kernels.stoppingCount(X, nrm)
                raw = G["data"].copy()
                if folded:
                    raw[foldMask(raw.shape[:2], 1, 3, 8443)] = flat
                p_ref, q_ref = referenceEmMap(raw, P, Q)
                try:
                    D = (
                        gpu._likelihoodResidentBackend(cp, np, X, P, Q)
                        if mode == "resident"
                        else gpu._likelihoodStreamedBackend(
                            cp, np, X, P, Q, max_bytes=7 * G["data"][0].nbytes, prefetch=False
                        )
                    )
                    po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    D["map"](D, D["P"], D["Q"], po, qo)
                    np.testing.assert_allclose(cp.asnumpy(po), p_ref, atol=2e-11, rtol=2e-11)
                    np.testing.assert_allclose(cp.asnumpy(qo), q_ref, atol=2e-11, rtol=2e-11)
                    np.testing.assert_array_equal(cp.asnumpy(po)[1:4], P[1:4])
                    np.testing.assert_array_equal(cp.asnumpy(qo)[4], Q[4])
                    D["map_q"](D, D["P"], D["Q"], qo)
                    np.testing.assert_allclose(cp.asnumpy(qo), q_ref, atol=2e-11, rtol=2e-11)
                    self.assertAlmostEqual(D["likelihood"](D, D["P"], D["Q"]), L_ref, places=9)
                    np.testing.assert_array_equal(
                        cp.asnumpy(gpu._foldCounts(D)), 2.0 * (np.ptp(raw, axis=2) != 0).sum(0)
                    )
                    if folded:
                        with self.assertRaisesRegex(ValueError, "without informative"):
                            gpu._fitNormalization(D, nrm, {})
                        dev, n = kernels.devianceFold(G, P, Q, 1, 3, 8443)
                        dev_obs, actual_n = gpu._foldDeviance(D, D["P"], D["Q"])
                        self.assertAlmostEqual(dev_obs, dev, places=9)
                        self.assertEqual(actual_n, n)
                    else:
                        self.assertEqual(gpu._fitNormalization(D, nrm, {}), n_ref)
                finally:
                    gpu._releaseCuda(cp)


if __name__ == "__main__":
    unittest.main()
