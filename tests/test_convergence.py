"""Check convergence safeguards against native CPU and CUDA likelihood kernels."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import assertValid, loadCupy, makeLikelihoodFixture, packGenotypes

from fastmixture2 import defaults, functions, gpu, kernels


### Apply one independent native EM map
def emMap(G, P, Q, y=None, fixed=False):
    p, q, t = P.copy(), np.empty_like(Q), np.zeros_like(Q)
    if fixed:
        kernels.stepQ(G, P, Q, t)
    else:
        kernels.accelP(G, P, p, Q, t)
    kernels.accelQ(Q, q, t, P.shape[0])
    if y is not None:
        kernels.superQ(q, y)
    return p, q


### Make an accelerated result conservative without replacing EM kernels
def weak(x, out, end):
    out[:] = x + 1e-8 * (end - x)


### Keep QN deliberately weaker than its real second EM map
def weakQn(_cp, q, _q1, q2, qo, p=None, _p1=None, p2=None, po=None):
    if p is not None:
        weak(p, po, p2)
    weak(q, qo, q2)


### Keep real CUDA maps productive beyond the former precision caps
def checkAdaptive(test):
    loadCupy()
    for K, limit in ((2, 14), (5, 38)):
        called, _, P, Q = makeLikelihoodFixture(M=120, N=30, K=K)
        G = packGenotypes(called)
        for mode in ("joint", "fixed", "supervised"):
            with test.subTest(K=K, mode=mode):
                fixed = mode == "fixed"
                y = np.arange(30, dtype=np.uint8) % (K + 1) if mode == "supervised" else None
                p, q = P.copy(), Q.copy()
                if y is not None:
                    kernels.superQ(q, y)
                pinned = q[y > 0].copy() if y is not None else None
                seen = []
                sqp = gpu._sqpProposal

                def slow(d, p, q, p1, p2, q1, q2, L, mixed, fixed, first):
                    po, qo = (p1, q1) if first else (p2, q2)
                    a = 0.01
                    if not fixed:
                        po[:] = p + a * (po - p)
                    qo[:] = q + a * (qo - q)
                    gpu._superQ(d, qo)
                    val = d["likelihood"](d, p if fixed else po, qo)
                    test.assertTrue(kernels.scoreImproves(val, L))
                    seen.append(mixed)
                    return val, first

                def sqpStep(cp, d, p, q, p1, p2, q1, q2, z, L, mixed, fixed, tol):
                    _, first = sqp(cp, d, p, q, p1, p2, q1, q2, z, L, mixed, fixed, tol)
                    return slow(d, p, q, p1, p2, q1, q2, L, mixed, fixed, first)

                with patch.object(gpu, "_sqpProposal", side_effect=sqpStep):
                    res = gpu.sqpRun(
                        G,
                        p,
                        q,
                        np.full(30, 240.0),
                        y,
                        {"iter": limit, "tole": 0.0, "check": 100, "quiet": True},
                        fixed=fixed,
                    )
                tail = defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
                test.assertEqual(seen, [True] * (limit - tail) + [False] * tail)
                test.assertEqual(res["iter"], limit)
                test.assertEqual(res["status"], "iteration limit")
                test.assertFalse(res["conv"])
                test.assertAlmostEqual(res["like"], kernels.loglike(G, p, q), places=8)
                assertValid(p, q)
                if fixed:
                    np.testing.assert_array_equal(p, P)
                if y is not None:
                    np.testing.assert_allclose(q[y > 0], pinned, atol=1e-15, rtol=0.0)


### Exercise a real backend with conservative SQP steps
def checkWindow(test, cuda=False):
    if cuda:
        loadCupy()
    _, G, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
    win = defaults.LIKELIHOOD_CONVERGENCE_WINDOW
    for storage in ("resident", "streamed") if cuda else ("cpu",):
        for mode in ("joint", "fixed", "supervised"):
            fixed = mode == "fixed"
            y = np.arange(Q.shape[0], dtype=np.uint8) % 4 if mode == "supervised" else None
            X = kernels.foldView(G, 1, 3, 83) if fixed else G
            nrm = (
                kernels.maskFold(G, 1, 3, 83)[1] if fixed else np.full(Q.shape[0], 2.0 * P.shape[0])
            )
            for limit in (win - 1, win, win + 1, 2 * win):
                with test.subTest(storage=storage, mode=mode, limit=limit):
                    p, q = P.copy(), Q.copy()
                    if y is not None:
                        kernels.superQ(q, y)
                    pinned = q[y > 0].copy() if y is not None else None
                    states, log, saves = [], [], []

                    def cpuStep(g, p, q, p1, p2, q1, q2, s, like, L, y, fixed):
                        _, first = step(g, p, q, p1, p2, q1, q2, s, like, L, y, fixed)
                        if not fixed:
                            weak(p, p1, p1 if first else p2)
                        weak(q, q1, q1 if first else q2)
                        if y is not None:
                            kernels.superQ(q1, y)
                        states.append(((p if fixed else p1).copy(), q1.copy()))
                        return like(g, p if fixed else p1, q1), True

                    def cudaStep(cp, d, p, q, p1, p2, q1, q2, z, L, mixed, fixed=False, tol=0.0):
                        _, first = step(cp, d, p, q, p1, p2, q1, q2, z, L, mixed, fixed, tol)
                        if not fixed:
                            weak(p, p1, p1 if first else p2)
                        weak(q, q1, q1 if first else q2)
                        gpu._superQ(d, q1)
                        states.append(((p if fixed else p1).get(), q1.get()))
                        return d["likelihood"](d, p if fixed else p1, q1), True

                    def backend(cp, np, g, p, q, run, gl=False, fixed=False, y=None):
                        if storage == "streamed":
                            d = gpu._likelihoodStreamedBackend(
                                cp,
                                np,
                                g,
                                p,
                                q,
                                max_bytes=7 * q.shape[0] * 12,
                                exact=True,
                                fixed=fixed,
                            )
                        else:
                            d = gpu._likelihoodResidentBackend(cp, np, g, p, q, fixed=fixed)
                        return gpu._prepareOptimizer(d, y, fixed)

                    def save(p, q, L, it):
                        saves.append((p.copy(), q.copy(), L, it))

                    module = gpu if cuda else functions
                    name = "_sqpProposal" if cuda else "_likelihoodSqpCandidate"
                    step = getattr(module, name)
                    run = {
                        "iter": limit,
                        "off": 1,
                        "tole": 1e-3 / kernels.stoppingCount(X, nrm),
                        "check": 100,
                        "quiet": True,
                        "log": log.append,
                        "save": save,
                    }
                    with (
                        patch.object(module, name, side_effect=cudaStep if cuda else cpuStep),
                        patch.object(gpu, "_selectBackend", side_effect=backend),
                        patch.object(defaults, "CHECKPOINT_INTERVAL", win + 1),
                    ):
                        res = module.likelihoodRun(X, p, q, nrm, y, run, fixed=fixed)
                    test.assertFalse(res["conv"])
                    test.assertEqual(res["iter"], limit + 1)
                    test.assertEqual(res["status"], "iteration limit")
                    test.assertEqual(
                        sum("accepted final EM improvement" in x for x in log), limit // win
                    )
                    test.assertAlmostEqual(res["like"], kernels.loglike(X, p, q), places=8)
                    assertValid(p, q)
                    if fixed:
                        np.testing.assert_array_equal(p, P)
                    if y is not None:
                        np.testing.assert_array_equal(q[y > 0], pinned)
                    if limit % win == 0:
                        a, b = emMap(X, *states[-1], y, fixed)
                        test.assertGreater(
                            kernels.loglike(X, a, b) - kernels.loglike(X, *states[-1]), 1e-3
                        )
                        np.testing.assert_allclose(p, a, atol=1e-12, rtol=1e-12)
                        np.testing.assert_allclose(q, b, atol=1e-12, rtol=1e-12)
                    np.testing.assert_array_equal(saves[-1][0], p)
                    np.testing.assert_array_equal(saves[-1][1], q)
                    test.assertEqual(saves[-1][2], res["like"])


### Compare conservative QN with two actual EM maps
def checkQn(test, cuda=False):
    cp = loadCupy() if cuda else None
    _, G, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
    for storage in ("resident", "streamed") if cuda else ("cpu",):
        for mode in ("joint", "fixed", "supervised"):
            fixed = mode == "fixed"
            y = np.arange(Q.shape[0], dtype=np.uint8) % 4 if mode == "supervised" else None
            q = Q.copy()
            if y is not None:
                kernels.superQ(q, y)
            a, b = emMap(G, P, q, y, fixed)
            a, b = emMap(G, a, b, y, fixed)
            L = kernels.loglike(G, P, q)
            ref = kernels.loglike(G, a, b)
            test.assertGreater(ref - L, 1e-3)
            if cuda:
                if storage == "streamed":
                    d = gpu._likelihoodStreamedBackend(
                        cp, np, G, P, q, max_bytes=7 * q.shape[0] * 12, exact=True, fixed=fixed
                    )
                else:
                    d = gpu._likelihoodResidentBackend(cp, np, G, P, q, fixed=fixed)
                gpu._prepareOptimizer(d, y, fixed)
                p1, p2, q1, q2 = (d[k] for k in ("p1", "p2", "q1", "q2"))
                with patch.object(gpu, "_qn", side_effect=weakQn):
                    val, first = gpu._likelihoodProposal(
                        d, d["P"], d["Q"], p1, p2, q1, q2, L, False, fixed, 1e-3
                    )
                tiny = d["likelihood"](d, d["P"] if fixed else p1, q1)
                po, qo = P if fixed else p2.get(), q2.get()
            else:
                p1, p2, q1, q2, t = (
                    np.empty_like(P),
                    np.empty_like(P),
                    np.empty_like(q),
                    np.empty_like(q),
                    np.zeros_like(q),
                )
                with (
                    patch.object(kernels, "extrapolateP", side_effect=weak),
                    patch.object(kernels, "extrapolateQ", side_effect=weak),
                ):
                    val, first = functions._emCandidate(
                        G,
                        P,
                        q,
                        None if fixed else p1,
                        None if fixed else p2,
                        q1,
                        q2,
                        t,
                        kernels.loglike,
                        L,
                        y,
                        1e-3,
                    )
                tiny = kernels.loglike(G, P if fixed else p1, q1)
                po, qo = P if fixed else p2, q2
            test.assertTrue(kernels.scoreImproves(tiny, L))
            test.assertLess(tiny - L, 1e-3)
            test.assertFalse(first)
            test.assertAlmostEqual(val, ref, places=9)
            np.testing.assert_allclose(po, a, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(qo, b, atol=1e-12, rtol=1e-12)


### A stationary EM map must still allow convergence at the existing boundary
def checkStationary(test, cuda=False):
    if cuda:
        loadCupy()
    G = kernels.likelihoodData(np.tile(np.float32([0.01, 0.98, 0.01]), (17, 7, 1)))
    P, Q = np.full((17, 3), 0.5), np.full((7, 3), 1.0 / 3.0)
    module = gpu if cuda else functions
    win = defaults.LIKELIHOOD_CONVERGENCE_WINDOW
    for fixed in (False, True):
        p, q, log = P.copy(), Q.copy(), []
        res = module.likelihoodRun(
            G,
            p,
            q,
            np.full(7, 34.0),
            None,
            {
                "iter": win + 1,
                "off": 1,
                "tole": 1e-9,
                "check": 100,
                "quiet": True,
                "log": log.append,
            },
            fixed=fixed,
        )
        test.assertTrue(res["conv"])
        test.assertEqual(res["iter"], win + 1)
        test.assertFalse(any("accepted final EM improvement" in x for x in log))
        test.assertAlmostEqual(res["like"], kernels.loglike(G, p, q), places=10)
        np.testing.assert_allclose(p, P, atol=1e-15, rtol=0.0)
        np.testing.assert_allclose(q, Q, atol=1e-15, rtol=0.0)


### Test CPU convergence and scalar acceleration with native kernels
class ConvergenceTest(unittest.TestCase):
    def test_called_em_rescue_restarts_zal_history(self):
        G, _, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
        seen = []

        def stalled(g, p, q, p1, p2, q1, q2, s, z, like, L, *args):
            seen.append((z["n"], z["i"]))
            z["n"], z["i"] = 3, 2
            return p, q, L - 1.0

        with patch.object(functions, "_sqpCandidate", side_effect=stalled):
            res = functions.sqpRun(
                G,
                P,
                Q,
                np.full(13, 62.0),
                None,
                {"iter": 2, "tole": 0.0, "check": 10, "quiet": True},
            )
        self.assertEqual(seen, [(0, 0), (0, 0)])
        self.assertEqual(res["status"], "iteration limit")
        self.assertAlmostEqual(res["like"], kernels.loglike(G, P, Q), places=10)

    def test_called_nonfinite_em_confirmation_preserves_accepted_state(self):
        G, _, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                p, q, saved = P.copy(), Q.copy(), []
                L = kernels.loglike(G, p, q)

                def save(p, q, L, it):
                    saved.append((p.copy(), q.copy(), L, it))

                with patch.object(functions, "_emCandidate", return_value=(np.nan, True)):
                    res = functions.sqpRun(
                        G,
                        p,
                        q,
                        np.full(13, 62.0),
                        None,
                        {"iter": 2, "tole": 1.0, "check": 10, "quiet": True, "save": save},
                        fixed=fixed,
                    )
                self.assertFalse(res["conv"])
                self.assertEqual(res["status"], "numerical failure")
                self.assertEqual(res["iter"], 1)
                self.assertGreater(res["like"], L)
                self.assertAlmostEqual(res["like"], kernels.loglike(G, p, q), places=10)
                np.testing.assert_array_equal(saved[-1][0], p)
                np.testing.assert_array_equal(saved[-1][1], q)
                self.assertEqual(saved[-1][2], res["like"])
                if fixed:
                    np.testing.assert_array_equal(p, P)

    def test_independent_em_resets_the_window_and_preserves_the_limit(self):
        checkWindow(self)

    def test_small_qn_gain_cannot_hide_base_em_progress(self):
        checkQn(self)

    def test_stationary_em_allows_convergence(self):
        checkStationary(self)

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
                patch.object(functions, "_likelihoodSqpCandidate", side_effect=candidate),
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
                        proposal = "_likelihoodSqpCandidate" if gl else "_sqpCandidate"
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
                            patch.object(functions, "_emCandidate", return_value=(rejected, True)),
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


### Require native CUDA kernels for convergence regressions
class CudaConvergenceTest(unittest.TestCase):
    def test_productive_sqp_keeps_float32_until_final_refinement(self):
        checkAdaptive(self)

    def test_likelihood_sqp_starts_after_only_the_requested_warmup(self):
        loadCupy()
        sqp, em, select = gpu._sqpProposal, gpu._likelihoodProposal, gpu._selectBackend
        for K in (3, 17):
            _, G, P, Q = makeLikelihoodFixture(M=120, N=30, K=K)
            for epochs in (0, 1):
                for mode in ("joint", "fixed", "supervised"):
                    with self.subTest(K=K, epochs=epochs, mode=mode):
                        fixed = mode == "fixed"
                        y = (
                            np.arange(Q.shape[0], dtype=np.uint8) % (K + 1)
                            if mode == "supervised" else None
                        )
                        p, q = P.copy(), Q.copy()
                        seen, warm, labels = [], [], []

                        def backend(*args, **kwargs):
                            d = select(*args, **kwargs)
                            batch = d["batch_map"]
                            gpu._superQ(d, d["Q"])
                            labels.append(d["Q"].get())

                            def step(*args, **kwargs):
                                warm.append(True)
                                return batch(*args, **kwargs)

                            d["batch_map"] = step
                            return d

                        def proposal(*args, **kwargs):
                            seen.append(("sqp", args[10]))
                            return sqp(*args, **kwargs)

                        def fallback(*args, **kwargs):
                            seen.append(("em", args[8]))
                            return em(*args, **kwargs)

                        run = {
                            "iter": 14, "tole": 0.0, "check": 100, "quiet": True,
                            "batches": 3, "hybrid_min_block_markers": 1,
                            "hybrid_warm_iterations": epochs,
                        }
                        with (
                            patch.object(gpu, "_selectBackend", side_effect=backend),
                            patch.object(gpu, "_sqpProposal", side_effect=proposal),
                            patch.object(gpu, "_likelihoodProposal", side_effect=fallback),
                        ):
                            res = gpu.likelihoodRun(
                                G, p, q, np.full(Q.shape[0], 2.0 * P.shape[0]), y, run,
                                rng=np.random.default_rng(43), fixed=fixed,
                            )
                        self.assertEqual(len(warm), 3 * epochs)
                        self.assertEqual(seen[0], ("sqp", False))
                        self.assertTrue(all(not mixed for _, mixed in seen))
                        self.assertEqual(sum(kind == "sqp" for kind, _ in seen), res["iter"])
                        self.assertLessEqual(res["iter"], run["iter"])
                        self.assertNotEqual(res["status"], "numerical failure")
                        self.assertAlmostEqual(res["like"], kernels.loglike(G, p, q), places=8)
                        assertValid(p, q)
                        if fixed:
                            np.testing.assert_array_equal(p, P)
                        if y is not None:
                            np.testing.assert_array_equal(q[y > 0], labels[0][y > 0])

    def test_independent_em_resets_the_window_and_preserves_the_limit(self):
        checkWindow(self, cuda=True)

    def test_small_qn_gain_cannot_hide_base_em_progress(self):
        checkQn(self, cuda=True)

    def test_stationary_em_allows_convergence(self):
        checkStationary(self, cuda=True)

    def test_cpu_em_rescue_compares_small_qn_gains_with_the_base_map(self):
        cp = loadCupy()
        called, _, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
        G = packGenotypes(called)
        for fixed in (False, True):
            d = gpu._residentBackend(cp, np, G, P, Q, fixed=fixed)
            gpu._prepareOptimizer(d, None, fixed)
            a, b = emMap(G, P, Q, fixed=fixed)
            a, b = emMap(G, a, b, fixed=fixed)
            L = kernels.loglike(G, P, Q)
            ref = kernels.loglike(G, a, b)
            p1, p2, q1, q2 = (d[k] for k in ("p1", "p2", "q1", "q2"))

            def jump(x, _first, end):
                weak(x, x, end)

            with (
                patch.object(kernels, "jumpP", side_effect=jump),
                patch.object(kernels, "jumpQ", side_effect=jump),
            ):
                val, first = gpu._cpuEmProposal(
                    d, G, P, d["P"], d["Q"], p1, p2, q1, q2, L, None, fixed, 1e-3
                )
            tiny = d["likelihood"](d, d["P"] if fixed else p1, q1)
            self.assertTrue(kernels.scoreImproves(tiny, L))
            self.assertLess(tiny - L, 1e-3)
            self.assertGreater(ref - L, 1e-3)
            self.assertFalse(first)
            self.assertAlmostEqual(val, ref, places=9)
            np.testing.assert_allclose(q2.get(), b, atol=1e-12, rtol=1e-12)
            if not fixed:
                np.testing.assert_allclose(p2.get(), a, atol=1e-12, rtol=1e-12)
