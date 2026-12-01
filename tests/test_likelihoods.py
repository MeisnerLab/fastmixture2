"""Regression tests for genotype likelihoods, Beagle I/O, and frequency caches."""

__author__ = "Jonas Meisner"

import gzip
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from itertools import product
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import (
    calledToLikelihood,
    cpuSqp,
    foldMask,
    makeLikelihoodFixture,
    packGenotypes,
    referenceEmMap,
    writeBeagle,
    writePlink,
)

from fastmixture2 import defaults, functions, gpu, kernels, shared, svd, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Write a small deterministic Beagle panel for frequency-cache tests
def _writeSeededBeagle(path, seed=914):
    rng = np.random.default_rng(seed)
    L = rng.dirichlet([0.4, 0.4, 0.4], (31, 11))
    writeBeagle(path, L)


### Build a likelihood cache with pooled marker frequencies
def _makeCachedFixture(tmp_path):
    source, cache = tmp_path / "source.beagle.gz", tmp_path / "panel.gl.npy"
    _writeSeededBeagle(source)
    G, _, M, _, _ = utils.readBeagle(source, cache)
    f = np.empty(M, dtype=np.float32)
    kernels.estimateFreq(G, f, empty=-1.0)
    utils._saveFrequencyCache(G, f)
    return source, cache, G, f


### Check CPU genotype likelihood maps, scoring, Beagle I/O, and CLI modes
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
                    np.testing.assert_allclose(qo, ref, atol=1e-12, rtol=0)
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
                        np.testing.assert_allclose(po, expected, atol=1e-12, rtol=0)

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
                    np.testing.assert_allclose(
                        out[0], kernels.loglike(G, P if fixed else p2, q2), atol=1e-11, rtol=1e-12
                    )
                    return out, (p1, p2, q1, q2)

                a, b = run(False), run(True)
                np.testing.assert_allclose(a[0][0], b[0][0], atol=1e-11, rtol=1e-12)
                self.assertEqual(a[0][1], b[0][1])
                for u, v in zip(a[1], b[1]):
                    if u is not None:
                        np.testing.assert_allclose(u, v, atol=1e-12, rtol=0)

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
                    np.testing.assert_allclose(qo, q_ref, atol=1e-12, rtol=0)
                    if not fixed:
                        np.testing.assert_allclose(po, p_ref, atol=1e-12, rtol=0)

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

    def test_likelihood_score_bounds_accumulation_error(self):
        M, N = 8193, 257
        x = np.float32(1.0 / 3.0)
        G = kernels.likelihoodData(np.full((M, N, 3), x, dtype=np.float32))
        P = np.full((M, 3), 0.5)
        Q = np.full((N, 3), 1.0 / 3.0)
        ref = M * N * np.log(float(x))
        np.testing.assert_allclose(kernels.loglike(G, P, Q), ref, atol=1e-7, rtol=1e-12)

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
                    np.testing.assert_allclose(kernels.loglike(X, P, Q), ref, atol=2e-8, rtol=1e-12)

    def test_beagle_output_metadata_uses_counted_allele(self):
        _, X, _, _ = makeLikelihoodFixture(M=2, N=2)
        L3 = X["data"].astype(np.float64)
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
        X = kernels.likelihoodData(calledToLikelihood(G))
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

            p_out, q_out = np.empty_like(P), np.empty_like(Q)
            p_hess, p_grad = np.empty((M, K, K)), np.empty_like(P)
            q_hess, q_grad = np.empty((N, K, K)), np.empty_like(Q)
            cpuSqp(L, P, Q, p_out, p_hess, p_grad, q_side=False, gl=True)
            cpuSqp(L, P, Q, q_out, q_hess, q_grad, q_side=True, gl=True)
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

    def test_likelihood_em_excludes_uniform_pairs_and_markers(self):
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
                np.testing.assert_allclose(po[s], pr, atol=1e-12, rtol=0)
                np.testing.assert_allclose(qo, qr, atol=1e-12, rtol=0)
                np.testing.assert_array_equal(po[0], P[0])
                np.testing.assert_array_equal(qo[0], Q[0])
                t.fill(0)
                if weighted:
                    kernels.stepBatchW(X, P, Q, t, u, w)
                else:
                    kernels.stepQ(X, P, Q, t)
                kernels.accelQ(Q, qo, t)
                np.testing.assert_allclose(qo, qr, atol=1e-12, rtol=0)

        # Appending uniform markers leaves active P/Q EM updates invariant
        _, G0, P0, Q0 = makeLikelihoodFixture(M=11, N=7, K=3)
        pad = np.full((17, 7, 3), flat, np.float32)
        padded = kernels.likelihoodData(np.concatenate((G0["data"], pad)))
        pp = np.concatenate((P0, np.full((17, 3), 0.4)))
        for fold, tiled in product((False, True), (False, True)):
            with (
                self.subTest(padded=True, fold=fold, tiled=tiled),
                patch.object(defaults, "EM_TILED_MIN_SAMPLES", 0 if tiled else 10**9),
            ):
                out = []
                for X, p in ((G0, P0), (padded, pp)):
                    X = kernels.foldView(X, 1, 4, 1881) if fold else X
                    po, qo, t = np.empty_like(p), np.empty_like(Q0), np.zeros_like(Q0)
                    kernels.accelP(X, p, po, Q0, t)
                    kernels.accelQ(Q0, qo, t)
                    out.append((po, qo))
                np.testing.assert_allclose(out[0][0], out[1][0][:11], atol=1e-12, rtol=0)
                np.testing.assert_allclose(out[0][1], out[1][1], atol=1e-12, rtol=0)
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
                if d <= 1e-8:
                    break
            expected[j] = p
        kernels.initP(G, P, y)
        np.testing.assert_allclose(P, expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(P[0], expected[0])

    def test_likelihood_scalar_qn_preserves_state_and_handles_roundoff(self):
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

        G = packGenotypes(np.zeros((2, 3), dtype=np.uint8))
        p, q = np.full((2, 2), 0.5), np.full((3, 2), 0.5)
        p1, p2 = np.empty_like(p), np.empty_like(p)
        q1, q2 = np.empty_like(q), np.empty_like(q)
        T, L = np.zeros_like(q), -100.0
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

    def test_likelihood_empty_training_rows_and_fold_counts(self):
        L = np.array([[[0.8, 0.1, 0.1]]], dtype=np.float32)
        P = np.array([[0.2, 0.5, 0.8]])
        Q = np.array([[0.2, 0.3, 0.5]])
        out, hess, grad = np.empty_like(P), np.empty((1, 3, 3)), np.empty_like(P)
        q_nrm = np.empty(1)
        folds, seed, fold = 2, 1881, -1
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

        flat = np.float32(1.0 / 3.0)
        L5 = np.full((5, 1, 3), flat, dtype=np.float32)
        L5[0, 0] = (0.8, 0.1, 0.1)
        seen = False
        for f in range(2):
            shared.countLikelihoodFold(L5, q_nrm, f, 2, 1881)
            self.assertIn(q_nrm[0], (0.0, 2.0))
            seen |= q_nrm[0] == 0.0
        self.assertTrue(seen)

    def test_likelihood_sqp_and_projection_use_blas_at_low_k(self):
        _, G, P, Q = makeLikelihoodFixture(M=31, N=19, K=3)
        q_out = np.empty_like(Q)
        S = functions.sqpState(P, Q, 31, Q.shape[0], fixed=True)
        with patch.object(functions.sqp, "updateBlas", wraps=functions.sqp.updateBlas) as update:
            functions.sqpMap(G, P, Q, None, q_out, S)
        self.assertEqual(update.call_count, 1)
        self.assertTrue(update.call_args.args[9])
        self.assertTrue(np.isfinite(q_out).all())
        np.testing.assert_allclose(q_out.sum(axis=1), 1.0, atol=1e-12, rtol=0)

        for N in (3, 64):
            _, G2, P2, Q2 = makeLikelihoodFixture(M=7, N=N, K=2)
            q_nrm = np.full(N, 2.0 * P2.shape[0])
            with patch.object(
                functions.sqp, "updateBlas", wraps=functions.sqp.updateBlas
            ) as update:
                functions.likelihoodRun(
                    G2, P2, Q2, q_nrm, None, {"iter": 1, "tole": 0.0, "check": 10, "quiet": True}
                )
            self.assertTrue(update.called)

    def test_beagle_cache_roundtrip(self):
        _, X, _, _ = makeLikelihoodFixture(M=12, N=5)
        L = X["data"]
        L3 = L.astype(np.float64)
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
                labels = []
                with patch.object(utils.gzip, "open", wraps=open_gzip) as opened:
                    _, _, _, _, cached = utils.readBeagle(beagle, cache, meta, samples=labels)
                self.assertTrue(cached)
                opened.assert_not_called()
                self.assertEqual(labels, [f"i{i}" for i in range(N)])
                self.assertEqual(
                    list(utils.variantRows(meta=meta)), list(utils.variantRows(beagle=beagle))
                )
            Path(f"{cache}.meta").unlink()
            with tempfile.TemporaryFile(mode="w+b") as meta:
                labels = []
                with patch.object(utils.gzip, "open", wraps=open_gzip) as opened:
                    _, _, _, _, cached = utils.readBeagle(beagle, cache, meta, samples=labels)
                self.assertTrue(cached)
                opened.assert_called_once()
                self.assertEqual(labels, [f"i{i}" for i in range(N)])
                self.assertEqual(
                    list(utils.variantRows(meta=meta)), list(utils.variantRows(beagle=beagle))
                )

    def test_estimate_freq_caches_gl_informative_count_for_stopping(self):
        _, G, _, _ = makeLikelihoodFixture(M=23, N=19, K=3)
        G["data"][::4, ::3] = np.float32(1 / 3)
        G["data"].setflags(write=False)
        expected = float(shared.informativeLikelihoodCount(G["data"]))
        f = np.empty(23, dtype=np.float32)
        kernels.estimateFreq(G, f, empty=-1.0)
        self.assertEqual(G["informative"], expected)
        with patch.object(
            shared, "informativeLikelihoodCount", side_effect=AssertionError("GL rescanned")
        ):
            self.assertEqual(kernels.stoppingCount(G, np.full(19, 46.0)), expected)

    def test_beagle_uncached_parse_batches_and_uniform_sample_rejection(self):
        _, X, _, _ = makeLikelihoodFixture(M=12, N=5)
        L = X["data"]
        with tempfile.TemporaryDirectory() as dr:
            beagle = Path(dr) / "tiny.beagle.gz"
            writeBeagle(beagle, L.astype(np.float64))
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

            # Final parse block retains informative samples and failed updates keep old cache
            tail, cache = Path(dr) / "tail.beagle.gz", Path(dr) / "tail.gl.npy"
            Lt = np.full((5, 3, 3), 1.0 / 3.0, dtype=np.float32)
            Lt[:2, 0] = (1, 0, 0)
            Lt[2:4, 1] = (0, 1, 0)
            Lt[-1, 2] = (0, 0, 1)
            writeBeagle(tail, Lt)
            with patch.object(defaults, "LIKELIHOOD_PARSE_BLOCK_BYTES", 96):
                G, _, M, N, cached = utils.readBeagle(tail, cache)
                self.assertEqual((M, N, cached), (5, 3, False))
                np.testing.assert_array_equal(G["data"], Lt)
                del G
                with gzip.open(tail, "rb") as inp:
                    lines = inp.readlines()
                lines[-1] = b"m4 A C 1+2+3"
                with gzip.open(tail, "wb") as out:
                    out.writelines(lines)
                with self.assertRaisesRegex(
                    ValueError, "Invalid Beagle likelihoods on marker row 6"
                ):
                    utils.readBeagle(tail, cache)
                np.testing.assert_array_equal(np.load(cache, allow_pickle=False), Lt)

            # Uniform-only sample is rejected
            Lu = L.copy()
            Lu[:, 2] = np.float32(1.0 / 3.0)
            uniform = Path(dr) / "uniform.beagle.gz"
            writeBeagle(uniform, Lu)
            with self.assertRaisesRegex(ValueError, "no informative genotype likelihoods"):
                utils.readBeagle(uniform)

    def test_beagle_cli_cache_and_mode_outputs(self):
        _, X, P, _ = makeLikelihoodFixture(M=18, N=6, K=3)
        L3 = X["data"].astype(np.float64)
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle = root / "tiny.beagle.gz"
            pth = root / "reference.P"
            yth = root / "reference.pop"
            writeBeagle(beagle, L3)
            utils.saveP(pth, P, rows=utils.variantRows(beagle=beagle))
            np.savetxt(yth, [1, 2, 3, 0, 0, 0], fmt="%d")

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

            for name, option in (
                ("Projection", ("--projection", str(pth))),
                ("Supervised", ("--supervised", str(yth))),
            ):
                mode_out = root / name.lower()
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
                        str(mode_out),
                        *option,
                    ]
                )
                console = StringIO()
                with redirect_stdout(console):
                    app.main(args)
                self.assertIn(f"{name} mode", console.getvalue())
                log = Path(f"{mode_out}.K3.s42.log").read_text()
                target = "Q" if name == "Projection" else "Q and P"
                self.assertIn(f"\tOptimizer: Bounded SQP/ZAL | {target} | EM/QN rescue\n", log)
                qth = Path(f"{mode_out}.K3.s42.Q")
                self.assertEqual(qth.read_text().splitlines()[0], "FID\tIID\tPOP1\tPOP2\tPOP3")

    def test_likelihood_modes_preserve_constraints_and_monotonicity(self):
        _, G, P0, _ = makeLikelihoodFixture(M=60, N=18, K=3)
        q_nrm = np.full(18, 2.0 * 60)
        run = {"iter": 4, "tole": 0.0, "check": 10, "quiet": True}

        # Unsupervised SVD/ALS initialization + likelihoodRun
        P, Q = utils.initializeUnsupervised(G, 3, np.random.default_rng(9))
        L0 = kernels.loglike(G, P, Q)
        res = functions.likelihoodRun(G, P, Q, q_nrm, None, run)
        self.assertGreaterEqual(res["like"], L0)
        self.assertTrue(np.all((P >= 1e-05) & (P <= 1.0 - 1e-05)))
        np.testing.assert_allclose(Q.sum(axis=1), 1.0, atol=1e-12, rtol=0)

        # Projection keeps P exact and improves Q
        P_fix = P0.copy()
        Q_fix = np.random.default_rng(91).dirichlet(np.ones(3), 18)
        L0 = kernels.loglike(G, P_fix, Q_fix)
        res = functions.hybridRun(G, P_fix, Q_fix, q_nrm, None, run, fixed=True)
        np.testing.assert_array_equal(P_fix, P0)
        np.testing.assert_allclose(Q_fix.sum(axis=1), 1.0, atol=1e-12, rtol=0)
        self.assertGreaterEqual(res["like"], L0)

        # Supervised initP/initQ + likelihoodRun preserves labelled rows
        rng = np.random.default_rng(92)
        y = np.zeros(18, dtype=np.uint8)
        y[:9] = np.repeat(np.arange(1, 4, dtype=np.uint8), 3)
        P_sup, Q_sup = rng.random((60, 3)), rng.random((18, 3))
        P_sup[:, np.unique(y[y > 0]) - 1] = 0.0
        kernels.initP(G, P_sup, y)
        kernels.initQ(Q_sup, y)
        expected = Q_sup[:9].copy()
        L0 = kernels.loglike(G, P_sup, Q_sup)
        res = functions.likelihoodRun(G, P_sup, Q_sup, q_nrm, y, run)
        np.testing.assert_array_equal(Q_sup[:9], expected)
        np.testing.assert_allclose(Q_sup.sum(axis=1), 1.0, atol=1e-12, rtol=0)
        self.assertTrue(np.all(np.isfinite(P_sup)))
        self.assertGreaterEqual(res["like"], L0)

    def test_likelihood_sqp_lazy_workspace_stall_fallback_and_boundaries(self):
        _, G, P, Q = makeLikelihoodFixture(M=12, N=7, K=2)
        q_nrm = np.full(Q.shape[0], 2.0 * P.shape[0])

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

        # Stall uses scalar EM fallback
        M, N = 20, 4
        L = np.zeros((M, N, 3), dtype=np.float32)
        L[..., 0] = 0.5
        L[..., 2] = 0.5
        Gs = kernels.likelihoodData(L)
        Ps, Qs = np.tile([0.1, 0.4], (M, 1)), np.tile([0.8, 0.2], (N, 1))
        p_ref = Ps.copy()
        before = kernels.loglike(Gs, Ps, Qs)
        res = functions.likelihoodRun(
            Gs,
            Ps,
            Qs,
            np.full(N, 2.0 * M),
            None,
            {"iter": 10, "tole": 0.0, "check": 20, "quiet": True},
            L0=before,
            fixed=True,
        )
        np.testing.assert_array_equal(Ps, p_ref)
        self.assertGreaterEqual(res["like"], before + 1.0)
        np.testing.assert_allclose(Qs.sum(axis=1), 1.0, atol=1e-12, rtol=0)

        # Malformed storage, folds, dimensions, or counts are rejected
        run = {"iter": 1, "tole": 0.0, "check": 10, "quiet": True}
        states = (
            (dict(G, samples=8), P.copy(), Q.copy(), q_nrm),
            (dict(G, fold=0, folds=0, fold_seed=1), P.copy(), Q.copy(), q_nrm),
            (G, P.copy(), Q[:-1].copy(), q_nrm),
            (G, P.copy(), Q.copy(), np.full(7, np.nan)),
        )
        for data, p, q, nrm in states:
            with self.assertRaises(ValueError):
                functions.likelihoodRun(data, p, q, nrm, None, run)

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
                    self.assertAlmostEqual(
                        res["like"], ref["like"], delta=64 * abs(np.spacing(ref["like"]))
                    )
                    np.testing.assert_allclose(p, a, atol=1e-12, rtol=1e-12)
                    np.testing.assert_allclose(q, b, atol=1e-12, rtol=1e-12)
                    self.assertGreaterEqual(res["like"], before)
                    np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-12, rtol=0)
                    if fixed:
                        np.testing.assert_array_equal(p, p0)
                    if y is not None:
                        np.testing.assert_array_equal(q[y > 0], q0[y > 0])

    def test_likelihood_fold_mask_and_cross_validation(self):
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

        _, G_cv, _, _ = makeLikelihoodFixture(M=36, N=15, K=2)
        G_cv["data"][::5, ::3] = np.float32(1 / 3)
        run = {"cv": 3, "iter": 2, "tole": 0.0, "check": 10, "quiet": True, "gpu": False}
        with (
            redirect_stdout(StringIO()),
            patch.object(
                shared,
                "informativeLikelihoodCount",
                side_effect=AssertionError("Fold counted twice"),
            ),
        ):
            res = app.cvRun(G_cv, None, None, None, 2, np.random.default_rng(93), run)
        self.assertEqual(res["metric"], "negative log-likelihood")
        self.assertTrue(np.isfinite(res["avg"]))
        self.assertTrue(np.isfinite(res["std"]))

    def test_likelihood_convergence_uses_a_mean_window(self):
        _, G, P, Q = makeLikelihoodFixture(M=20, N=10)
        q_nrm = np.full(Q.shape[0], 2.0 * P.shape[0])
        gain = iter([0.01] + [1.0] * 10)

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

    def test_beagle_cli_options_and_preflight_validation(self):
        parser = buildParser()
        args = parser.parse_args(["--beagle", "x.beagle.gz", "-k", "3"])
        self.assertEqual(args.beagle, "x.beagle.gz")
        self.assertIs(args.bfile, None)
        self.assertIs(args.gl_cache, None)
        self.assertFalse(args.save_gl_cache)
        self.assertTrue(
            parser.parse_args(
                ["--beagle", "x.beagle.gz", "-k", "3", "--save-gl-cache"]
            ).save_gl_cache
        )
        with tempfile.TemporaryDirectory() as dr:
            beagle, pth, yth = (Path(dr) / name for name in ("x.beagle.gz", "p.txt", "y.txt"))
            for p in (beagle, pth, yth):
                p.touch()
            for option in (("--projection", str(pth)), ("--supervised", str(yth)), ("--cv", "3")):
                args = parser.parse_args(["--beagle", str(beagle), "-k", "3", *option])
                app._validateArgs(args)
                args.gpu = True
                app._validateArgs(args)
            missing = Path(dr) / "missing.P"
            with self.assertRaises(FileNotFoundError) as err:
                app._validateArgs(
                    parser.parse_args(
                        ["--beagle", str(beagle), "-k", "3", "--projection", str(missing)]
                    )
                )
            self.assertIn(str(missing), str(err.exception))
            for option in (("--tole", "nan"), ("--cv-tole", "inf"), ("--seed", str(1 << 63))):
                with self.assertRaises(ValueError):
                    app._validateArgs(
                        parser.parse_args(["--beagle", str(beagle), "-k", "3", *option])
                    )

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
        ref = np.array([[[0.0, 1e-30, 1.0], [0.5, 0.0, 0.5], [0.6, 0.4, 0.0]]], np.float32)
        for writable in (False, True):
            with self.subTest(writable=writable):
                L = ref.copy()
                L[ref == 0] = -0.0
                L.flags.writeable = writable
                G = kernels.likelihoodData(L)
                np.testing.assert_array_equal(G["data"].view(np.uint32), ref.view(np.uint32))
                self.assertEqual(np.shares_memory(G["data"], L), writable)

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
        info = np.ptp(G["data"], axis=2) != 0
        run = {"iter": 1, "tole": defaults.OPTIMIZER_TOLERANCE, "check": 100, "quiet": True}
        for fold in (None, 0, 1, 2):
            x, xp = G, G_pad
            nr, nrp = np.full(7, 16.0), np.full(7, 176.0)
            train = info
            if fold is not None:
                x, nr = kernels.maskFold(G, fold, 3, 8411)
                xp, nrp = kernels.maskFold(G_pad, fold, 3, 8411)
                train = info & ~foldMask(info.shape, fold, 3, 8411)
                np.testing.assert_array_equal(nrp, nr)
            n = np.count_nonzero(train)
            tol = n * run["tole"]
            for data, p, nrm in ((x, P, nr), (xp, p_pad, nrp)):
                self.assertEqual(kernels.stoppingCount(data, nrm), n)
                for scale in (0.5, 1.0, 2.0):

                    def candidate(g, p, q, p1, p2, q1, q2, s, like, L, *args):
                        np.copyto(p1, p)
                        np.copyto(q1, q)
                        return L + scale * tol, True

                    with (
                        self.subTest(fold=fold, markers=len(p), scale=scale),
                        patch.object(defaults, "LIKELIHOOD_CONVERGENCE_WINDOW", 1),
                        patch.object(functions, "_likelihoodSqpCandidate", side_effect=candidate),
                    ):
                        res = functions.likelihoodRun(
                            data, p.copy(), Q.copy(), nrm, None, run, L0=0.0
                        )
                        conv = scale <= 1.0
                        self.assertEqual(res["conv"], conv)
                        self.assertEqual(res["status"], "converged" if conv else "iteration limit")


### Check likelihood frequency sidecars, generation guards, and CLI lifecycle
class FrequencyCacheTest(unittest.TestCase):
    def test_cli_keeps_cached_frequencies_until_restarts_finish(self):
        for gl in (False, True):
            with self.subTest(gl=gl), tempfile.TemporaryDirectory() as dr:
                root = Path(dr)
                if gl:
                    source, cache, G, cached = _makeCachedFixture(root)
                    opts = ["--beagle", str(source), "--gl-cache", str(cache)]
                else:
                    rng = np.random.default_rng(916)
                    raw = rng.integers(0, 3, (31, 11), dtype=np.uint8)
                    raw[0] = 9
                    source = root / "panel"
                    writePlink(source, raw)
                    G, _, _, _ = utils.readPlink(source)
                    cached = G["freq"]
                    opts = ["--bfile", str(source)]
                ref = np.empty(G["data"].shape[0], dtype=np.float32)
                kernels.estimateFreq(
                    {key: value for key, value in G.items() if key != "freq"}, ref, empty=-1.0
                )
                np.testing.assert_array_equal(cached, ref)
                for n in (0, 1):
                    seen = []

                    def fit(X, *_args, **_kw):
                        self.assertEqual("freq" in X, bool(n))
                        seen.append(X)
                        return {"like": -1.0, "iter": 1, "conv": True, "status": "converged"}

                    def restart(X, _P, _Q, _nrm, _rng, _run, res, count):
                        self.assertEqual(count, 1)
                        self.assertIs(X, seen[0])
                        self.assertIn("freq", X)
                        f = np.empty_like(ref)
                        kernels.estimateFreq(X, f, empty=-1.0)
                        np.testing.assert_array_equal(f, ref)
                        return res

                    args = opts + [
                        "--K",
                        "3",
                        "--random-init",
                        "--threads",
                        "1",
                        "--iter",
                        "1",
                        "--restarts",
                        str(n),
                        "--out",
                        str(root / f"fit{n}"),
                    ]
                    with (
                        self.subTest(restarts=n),
                        patch.object(functions, "hybridRun", side_effect=fit),
                        patch.object(functions, "restartRun", side_effect=restart) as repeat,
                        patch.object(
                            shared,
                            "estimateFreqPacked",
                            side_effect=AssertionError("BED rescanned"),
                        ),
                        patch.object(
                            shared,
                            "estimateLikelihoodFreq",
                            side_effect=AssertionError("GL rescanned"),
                        ),
                        redirect_stdout(StringIO()),
                    ):
                        app.main(buildParser().parse_args(args))
                    self.assertEqual(repeat.call_count, n)
                    self.assertEqual(len(seen), 1)
                    self.assertNotIn("freq", seen[0])

    def test_metadata_keeps_its_generation_when_cache_is_replaced(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            source, cache, G, _ = _makeCachedFixture(root)
            saved = json.loads(Path(f"{cache}.json").read_text())
            replacement = root / "replacement.npy"
            np.save(replacement, G["data"][..., ::-1])
            os.replace(replacement, cache)
            utils._writeLikelihoodMeta(cache, saved)
            self.assertIsNone(utils._openLikelihoodCache(cache, utils._beagleKey(source)))

    def test_cached_initialization_reuses_exact_frequencies_without_native_scan(self):
        with (
            tempfile.TemporaryDirectory() as dr,
            patch.object(defaults, "INITIALIZATION_MARKERS", 19),
            patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
        ):
            tmp_path = Path(dr)
            source, cache = tmp_path / "source.beagle.gz", tmp_path / "panel.gl.npy"
            _writeSeededBeagle(source)
            G, _, _, _, _ = utils.readBeagle(source, cache)
            f = np.empty(G["data"].shape[0], dtype=np.float32)
            kernels.estimateFreq(G, f, empty=-1.0)
            raw_key = utils._likelihoodCacheKey(cache)
            p0, q0 = utils.initializeUnsupervised(G, 3, np.random.default_rng(17), strict=False)
            self.assertEqual(utils._likelihoodCacheKey(cache), raw_key)
            with patch.object(
                utils.gzip, "open", side_effect=AssertionError("source decompressed")
            ):
                loaded, _, _, _, reused = utils.readBeagle(source, cache)
            self.assertTrue(reused and "freq" in loaded)
            np.testing.assert_array_equal(loaded["freq"], f)
            with patch.object(
                shared, "estimateLikelihoodFreq", side_effect=AssertionError("GL rescanned")
            ):
                p1, q1 = utils.initializeUnsupervised(
                    loaded, 3, np.random.default_rng(17), strict=False
                )
            np.testing.assert_allclose(p0, p1, atol=1e-12, rtol=0)
            np.testing.assert_allclose(q0, q1, atol=1e-12, rtol=0)

    def test_frequency_cache_preserves_empty_sentinel_and_cv_uses_training_only(self):
        with tempfile.TemporaryDirectory() as dr:
            tmp_path = Path(dr)
            source, cache, G, f = _makeCachedFixture(tmp_path)
            G, _, _, _, _ = utils.readBeagle(source, cache)
            G["freq"] = np.full_like(f, -1.0)
            out = np.empty_like(f)
            kernels.estimateFreq(G, out)
            np.testing.assert_array_equal(out, 0.5)
            kernels.estimateFreq(G, out, empty=-1.0)
            np.testing.assert_array_equal(out, -1.0)
            X = kernels.foldView(G, 1, 3, 1881)
            expected = np.empty_like(f)
            shared.estimateLikelihoodFreq(G["data"], expected, 1, 3, 1881, -1.0)
            kernels.estimateFreq(X, out, empty=-1.0)
            np.testing.assert_array_equal(out, expected)
            before = (tmp_path / "panel.gl.npy.freq.npy").read_bytes()
            utils._saveFrequencyCache(X, out)
            self.assertEqual((tmp_path / "panel.gl.npy.freq.npy").read_bytes(), before)

    def test_replaced_generation_rejects_stale_frequency_writes(self):
        for replacement in ("source", "raw_cache"):
            with self.subTest(replacement=replacement), tempfile.TemporaryDirectory() as dr:
                tmp_path = Path(dr)
                source, cache, old, f = _makeCachedFixture(tmp_path)
                if replacement == "source":
                    _writeSeededBeagle(source, seed=915)
                else:
                    fresh = tmp_path / "replacement.npy"
                    np.save(fresh, old["data"])
                    os.replace(fresh, cache)
                new, _, _, _, reused = utils.readBeagle(source, cache)
                self.assertTrue(not reused and "freq" not in new)
                utils._saveFrequencyCache(old, f)
                self.assertNotIn(
                    "frequencies", json.loads((tmp_path / "panel.gl.npy.json").read_text())
                )
                actual = np.empty_like(f)
                kernels.estimateFreq(new, actual, empty=-1.0)
                utils._saveFrequencyCache(new, actual)
                loaded, _, _, _, reused = utils.readBeagle(source, cache)
                self.assertTrue(reused)
                np.testing.assert_array_equal(loaded["freq"], actual)

    def test_invalid_frequency_sidecar_does_not_rebuild_valid_raw_cache(self):
        for corruption in (
            "missing",
            "replaced",
            "version",
            "shape",
            "dtype",
            "nan",
            "range",
            "truncated",
        ):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as dr:
                tmp_path = Path(dr)
                source, cache, _, f = _makeCachedFixture(tmp_path)
                sidecar = tmp_path / "panel.gl.npy.freq.npy"
                meta = tmp_path / "panel.gl.npy.json"
                saved = json.loads(meta.read_text())
                if corruption == "missing":
                    sidecar.unlink()
                elif corruption == "version":
                    saved["frequencies"]["version"] = defaults.LIKELIHOOD_FREQUENCY_VERSION + 1
                else:
                    bad = f.copy()
                    if corruption == "shape":
                        bad = bad[:-1]
                    elif corruption == "dtype":
                        bad = bad.astype(np.float64)
                    elif corruption == "nan":
                        bad[0] = np.nan
                    elif corruption == "range":
                        bad[0] = 1.1
                    np.save(sidecar, bad)
                    if corruption == "truncated":
                        sidecar.write_bytes(b"incomplete")
                    if corruption != "replaced":
                        saved["frequencies"].update(utils._likelihoodCacheKey(sidecar))
                meta.write_text(json.dumps(saved))
                with patch.object(
                    utils.gzip, "open", side_effect=AssertionError("raw cache rebuilt")
                ):
                    G, _, _, _, reused = utils.readBeagle(source, cache)
                self.assertTrue(reused and "freq" not in G)
                actual = np.empty_like(f)
                kernels.estimateFreq(G, actual, empty=-1.0)
                np.testing.assert_array_equal(actual, f)
                utils._saveFrequencyCache(G, actual)
                loaded, _, _, _, _ = utils.readBeagle(source, cache)
                np.testing.assert_array_equal(loaded["freq"], f)

    def test_frequency_sidecar_write_failure_and_input_aliasing(self):
        with tempfile.TemporaryDirectory() as dr, patch.object(defaults, "SVD_POWER_ITERATIONS", 0):
            tmp_path = Path(dr)
            source = tmp_path / "source.beagle.gz"
            _writeSeededBeagle(source)
            G, _, _, _, _ = utils.readBeagle(source)
            utils.initializeUnsupervised(G, 3, np.random.default_rng(17), strict=False)
            self.assertEqual(list(tmp_path.iterdir()), [source])
            cache = tmp_path / "panel.gl.npy"
            G, _, _, _, _ = utils.readBeagle(source, cache)
            with patch.object(utils.os, "replace", side_effect=OSError("read-only cache")):
                p, q = utils.initializeUnsupervised(G, 3, np.random.default_rng(17), strict=False)
            self.assertTrue(np.all(np.isfinite(p)) and np.all(np.isfinite(q)))
            self.assertFalse(list(tmp_path.glob(".fastmixture2-freq-*")))
            loaded, _, _, _, reused = utils.readBeagle(source, cache)
            self.assertTrue(reused and "freq" not in loaded)

        for alias in ("direct", "symlink", "hardlink"):
            with self.subTest(alias=alias), tempfile.TemporaryDirectory() as dr:
                tmp_path = Path(dr)
                source = tmp_path / "source.beagle.gz"
                _writeSeededBeagle(source)
                cache = tmp_path / "panel.gl.npy"
                sidecar = tmp_path / "panel.gl.npy.freq.npy"
                if alias == "direct":
                    source.rename(sidecar)
                    source = sidecar
                elif alias == "symlink":
                    sidecar.symlink_to(source)
                else:
                    os.link(source, sidecar)
                args = buildParser().parse_args(["--beagle", str(source), "-k", "3"])
                with self.assertRaisesRegex(
                    ValueError, "Likelihood frequency cache path aliases Beagle input"
                ):
                    app._validatePaths(
                        args, *(tmp_path / x for x in ("q", "p", "se", "log")), cache
                    )

    def test_beagle_read_fused_frequencies_match_rescan_and_persist_cache(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            source = root / "source.beagle.gz"
            cache = root / "panel.gl.npy"
            _writeSeededBeagle(source)
            G_ref, _, M, _, _ = utils.readBeagle(source)
            f_ref = np.empty(M, dtype=np.float32)
            shared.estimateLikelihoodFreq(G_ref["data"], f_ref, -1, 1, 0, -1.0)
            with patch.object(defaults, "LIKELIHOOD_PARSE_BLOCK_BYTES", 512):
                G_tmp, _, _, _, _ = utils.readBeagle(source, freq=True)
                G_c, _, _, _, cached = utils.readBeagle(source, cache, freq=True)
            self.assertFalse(cached)
            np.testing.assert_array_equal(G_tmp["freq"], f_ref)
            np.testing.assert_array_equal(G_c["freq"], f_ref)
            with patch.object(
                shared, "estimateLikelihoodFreq", side_effect=AssertionError("GL rescanned")
            ):
                loaded, _, _, _, reused = utils.readBeagle(source, cache, freq=True)
                self.assertTrue(reused and "freq" in loaded)
                np.testing.assert_array_equal(loaded["freq"], f_ref)
                f_got = np.empty(M, dtype=np.float32)
                kernels.estimateFreq(loaded, f_got, empty=-1.0)
                np.testing.assert_array_equal(f_got, f_ref)

            # Mutating source while rebuilding cache must not clobber the previously valid cache
            cache_bytes = cache.read_bytes()
            meta_bytes = Path(f"{cache}.json").read_bytes()
            orig_write = utils._writeBeagleData

            def mutateDuringParse(*a, **kw):
                res = orig_write(*a, **kw)
                _writeSeededBeagle(source, seed=999)
                return res

            with (
                patch.object(utils, "_openLikelihoodCache", return_value=None),
                patch.object(utils, "_writeBeagleData", side_effect=mutateDuringParse),
                self.assertRaisesRegex(ValueError, "Beagle input changed"),
            ):
                utils.readBeagle(source, cache, freq=True)
            self.assertEqual(cache.read_bytes(), cache_bytes)
            self.assertEqual(Path(f"{cache}.json").read_bytes(), meta_bytes)

            # _retainFrequencies does not cache frequencies on writable likelihood arrays
            L_rw = G_ref["data"].copy()
            G_rw = kernels.likelihoodData(L_rw, check=False)
            utils._retainFrequencies(G_rw, f_ref)
            self.assertNotIn("freq", G_rw)
            L_rw.setflags(write=False)
            utils._retainFrequencies(G_rw, f_ref)
            np.testing.assert_array_equal(G_rw["freq"], f_ref)

    def test_decimal_scale_ascii_whitespace_and_concurrent_cache_safety(self):
        # Exact decimal scale table accepts 1e300 and tiny subnormal-adjacent powers
        out = np.empty((1, 3), dtype=np.float32)
        for line, want in (
            (b"m1 A G 1e300 0 0\n", [1.0, 0.0, 0.0]),
            (b"m2 A G 9.9999999999992e299 0 0\n", [1.0, 0.0, 0.0]),
            (b"m3 A G 0.1e301 0 0\n", [1.0, 0.0, 0.0]),
            (b"m4 A G 1e-300 1e-300 1e-300\n", [1.0 / 3.0] * 3),
            (b"m5 A G 1e-308 1e-308 1e-308\n", [1.0 / 3.0] * 3),
        ):
            self.assertEqual(shared.parseLikelihoodLine(out, line), 0)
            np.testing.assert_allclose(out[0], want, rtol=1e-6, atol=1e-6)

        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            # Non-ASCII/vertical whitespace matches shared.pyx ASCII-only Beagle delimiters
            src_vt = root / "vt.beagle.gz"
            with gzip.open(src_vt, "wb") as dst:
                dst.write(b"marker allele1 allele2 S1 S1 S1\n")
                dst.write(b"m1\x0btag\tA\tG\t1\t0\t0\n")
            meta_vt = BytesIO()
            samples_vt = []
            _, _, M, N, _ = utils.readBeagle(src_vt, meta=meta_vt, samples=samples_vt)
            self.assertEqual((M, N), (1, 1))
            self.assertEqual(samples_vt, ["S1"])
            self.assertEqual(meta_vt.getvalue(), b"m1\x0btag\tG\tA\n")
            c_pth = root / "nbsp.npy"
            c_pth.write_bytes(b"x")
            m_pth = root / "nbsp.npy.meta"
            m_pth.write_text("S1\nrs1\u00a0a\tA\tG\n", encoding="utf-8")
            key = utils._likelihoodCacheKey(c_pth)
            saved = {**key, "metadata": utils._likelihoodCacheKey(m_pth)}
            names = []
            self.assertTrue(
                utils._readCachedBeagleMeta(str(c_pth), key, BytesIO(), names, 1, 1, None, saved)
            )
            self.assertEqual(names, ["S1"])

            # Peer-published cache is adopted by _cacheBeagle without clobbering inode or metadata
            source, cache, _, _ = _makeCachedFixture(root)
            stat0 = os.stat(cache)
            meta0 = Path(f"{cache}.json").read_bytes()
            key_src = utils._beagleKey(source)
            orig_open = utils._openLikelihoodCache
            calls = {"n": 0}

            def openPeer(*a, **kw):
                calls["n"] += 1
                return None if calls["n"] == 1 else orig_open(*a, **kw)

            with patch.object(utils, "_openLikelihoodCache", side_effect=openPeer):
                G_peer, _, _, _, cached = utils.readBeagle(source, cache, freq=True)
            self.assertFalse(cached)
            self.assertEqual(os.stat(cache).st_ino, stat0.st_ino)
            self.assertEqual(Path(f"{cache}.json").read_bytes(), meta0)
            self.assertIsNotNone(G_peer["data"])

            # Replaced cache before metadata write fails checkKey without overwriting .json
            orig_cache = utils._cacheBeagle

            def replaceAfterCache(*a, **kw):
                res = orig_cache(*a, **kw)
                tmp = root / "other.npy"
                np.save(tmp, np.zeros_like(res[0]))
                os.replace(tmp, bad_cache)
                return res

            bad_cache = root / "race.gl.npy"
            with (
                patch.object(utils, "_cacheBeagle", side_effect=replaceAfterCache),
                self.assertRaisesRegex(ValueError, "Likelihood cache changed"),
            ):
                utils.readBeagle(source, bad_cache)
            self.assertFalse(Path(f"{bad_cache}.json").exists())

            # Stale frequency cache publish refuses to overwrite a newer cache generation
            tmp_f = root / "f_only.gl.npy"
            G_f, _, _, _, _ = utils.readBeagle(source, tmp_f)
            f_path, f_key = G_f["frequency_cache"]
            G_f["frequency_cache"] = (f_path, {**f_key, "cache_size": f_key["cache_size"] + 1})
            utils._saveFrequencyCache(G_f, np.zeros(G_f["data"].shape[0], dtype=np.float32))
            self.assertFalse(Path(f"{tmp_f}.freq.npy").exists())

            # NpzFile at cache path is closed cleanly and triggers cache rebuild
            npz_cache = root / "bad_npz.gl.npy"
            np.savez(npz_cache, a=np.zeros((2, 2, 3), dtype=np.float32))
            os.replace(f"{npz_cache}.npz", npz_cache)
            k_npz = utils._likelihoodCacheKey(npz_cache)
            utils._writeLikelihoodMeta(npz_cache, {**key_src, **k_npz, "markers": 2, "samples": 2})
            self.assertIsNone(utils._openLikelihoodCache(npz_cache, key_src))

            # Bucket cache survives truncation and adopts peer hits without recopying
            self.assertIsNone(
                utils._localLikelihoods(str(cache), (2, 2, 3), os.path.getsize(cache) + 64, None)
            )
            with (
                patch.object(
                    utils, "_bucketPath", side_effect=lambda p, m=None: str(p) == str(cache)
                ),
                patch.object(utils, "_openLikelihoodCache", return_value=None),
                patch.object(
                    utils, "_localLikelihoods", side_effect=AssertionError("re-downloaded")
                ),
            ):
                G_bkt, _, _, _, cached_bkt = utils.readBeagle(source, cache, freq=True)
            self.assertFalse(cached_bkt)
            self.assertEqual(os.stat(cache).st_ino, stat0.st_ino)
            self.assertIsNotNone(G_bkt["data"])


if __name__ == "__main__":
    unittest.main()
