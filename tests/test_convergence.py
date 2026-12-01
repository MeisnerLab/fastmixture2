"""Check convergence safeguards against native CPU and CUDA likelihood kernels."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import (
    assertValid,
    cudaSession,
    makeFixture,
    makeLikelihoodFixture,
    packGenotypes,
    referenceEmMap,
)

from fastmixture2 import defaults, functions, gpu, kernels


### Apply one independent native EM map
def emMap(G, P, Q, y=None, fixed=False):
    p, q, t = P.copy(), np.empty_like(Q), np.zeros_like(Q)
    if fixed:
        kernels.stepQ(G, P, Q, t)
    else:
        kernels.accelP(G, P, p, Q, t)
    kernels.accelQ(Q, q, t)
    if y is not None:
        kernels.superQ(q, y)
    return p, q


### Make an accelerated result conservative without replacing EM kernels
def weak(x, out, end):
    out[:] = x + 1e-8 * (end - x)


### Keep QN deliberately weaker than its real second EM map
def weakQn(_cp, q, _q1, q2, qo, p=None, _p1=None, p2=None, po=None, w=None, red=None):
    if p is not None:
        weak(p, po, p2)
    weak(q, qo, q2)


### Make a valid but needlessly conservative ZAL proposal
def weakZal(p, q, p1, p2, q1, q2, *_args):
    p1[:] = p + 1e-6 * (p2 - p)
    q1[:] = q + 1e-6 * (q2 - q)
    return True


### Ensure a tiny acceleration gain cannot stop a productive SQP iteration
def checkZalConvergence(test, cuda=False):
    m, n, _, g, p0, q0 = makeFixture()
    g = packGenotypes(g)
    module = gpu if cuda else functions
    proposal = (lambda _cp, *args, **_kwargs: weakZal(*args)) if cuda else weakZal
    tol = 1e-4
    for fixed in (False, True):
        p, q = p0.copy(), q0.copy()
        p1, p2 = (None, None) if fixed else (np.empty_like(p), np.empty_like(p))
        q1, q2 = np.empty_like(q), np.empty_like(q)
        state = functions.sqpState(np.empty((0, q.shape[1])) if fixed else p, q, fixed=fixed)
        functions.sqpMap(g, p, q, p1, q1, state)
        functions.sqpMap(g, p if fixed else p1, q1, p2, q2, state)
        expected = kernels.loglikeMissing(g, p if fixed else p2, q2)
        initial = kernels.loglikeMissing(g, p, q)
        test.assertGreater(expected - initial, tol * m * n)
        with patch.object(module, "_zalExtrapolate", side_effect=proposal):
            result = module.sqpRun(
                g,
                p,
                q,
                np.full(n, 2.0 * m),
                None,
                {"iter": 1, "tole": tol, "check": 1, "quiet": True},
                fixed=fixed,
            )
        test.assertFalse(result["conv"])
        test.assertAlmostEqual(result["like"], expected, places=6)


### Ensure a small mixed gain triggers exact polish and continues productive steps
def checkMixedPolish(test):
    m, n, _, g, p0, q0 = makeFixture()
    g = packGenotypes(g)
    for fixed in (False, True):
        for gains in ((0.25, 0.25, 0.25), (0.25, 0.25, 2.0, 0.25)):
            p, q = p0.copy(), q0.copy()
            modes, log = [], []

            def proposal(_cp, _d, p, q, _p1, p2, _q1, q2, _z, L, mixed, _fixed, _tol):
                if not fixed:
                    p2[:] = p
                q2[:] = q
                gain = gains[min(len(modes), len(gains) - 1)]
                modes.append(mixed)
                return L + gain, False

            with patch.object(gpu, "_sqpProposal", side_effect=proposal):
                result = gpu.sqpRun(
                    g,
                    p,
                    q,
                    np.full(n, 2.0 * m),
                    None,
                    {
                        "iter": 40,
                        "tole": 1.0 / (m * n),
                        "check": 1,
                        "quiet": True,
                        "log": log.append,
                    },
                    L0=0.0,
                    fixed=fixed,
                )
            test.assertEqual(modes, [True] + [False] * (len(gains) - 1))
            test.assertTrue(result["conv"])
            test.assertEqual(result["iter"], len(gains))
            test.assertEqual(result["like"], sum(gains))
            test.assertTrue(any("switching to float64 SQP statistics" in x for x in log))


### Ensure a conservative SQP step checks an independent EM map
def checkFinalRescue(test, cuda=False):
    m, n, _, g, p0, q0 = makeFixture()
    g0, g = g, packGenotypes(g)
    module = gpu if cuda else functions
    tol = 1e-6
    for fixed in (False, True):
        p, q = p0.copy(), q0.copy()
        p1, q1 = referenceEmMap(g0, p, q)
        ps = p if fixed else p + 1e-6 * (p1 - p)
        qs = q + 1e-6 * (q1 - q)
        L = kernels.loglikeMissing(g, p, q)
        Ls = kernels.loglikeMissing(g, ps, qs)
        pe, qe = referenceEmMap(g0, ps, qs)
        Le = kernels.loglikeMissing(g, ps if fixed else pe, qe)
        test.assertGreater(Ls, L)
        test.assertLess(Ls - L, tol * m * n)
        test.assertGreater(Le - L, tol * m * n)

        def candidate(_g, p, _q, _p1, p2, _q1, q2, *_args, **_kwargs):
            if not fixed:
                p2[:] = ps
            q2[:] = qs
            return Ls, False

        def proposal(cp, d, p, _q, _p1, p2, _q1, q2, *_args):
            if not fixed:
                p2[:] = cp.asarray(ps)
            q2[:] = cp.asarray(qs)
            return d["likelihood"](d, p if fixed else p2, q2), False

        name = "_sqpProposal" if cuda else "_sqpCandidate"
        with patch.object(module, name, side_effect=proposal if cuda else candidate):
            result = module.sqpRun(
                g,
                p,
                q,
                np.full(n, 2.0 * m),
                None,
                {"iter": 1, "tole": tol, "check": 1, "quiet": True},
                L0=L,
                fixed=fixed,
            )
        test.assertFalse(result["conv"])
        test.assertGreaterEqual(result["like"], Le - 1e-8)
        test.assertAlmostEqual(result["like"], kernels.loglikeMissing(g, p, q), places=8)
        assertValid(p, q)
        if fixed:
            np.testing.assert_array_equal(p, p0)


### Keep real CUDA maps productive beyond the former precision caps
def checkAdaptive(test):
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
                sqp_step = gpu._sqpProposal

                def sqpStep(cp, d, p, q, p1, p2, q1, q2, z, L, mixed, fixed, tol):
                    _, first = sqp_step(cp, d, p, q, p1, p2, q1, q2, z, L, mixed, fixed, tol)
                    po, qo = (p1, q1) if first else (p2, q2)
                    if not fixed:
                        po[:] = p + 0.01 * (po - p)
                    qo[:] = q + 0.01 * (qo - q)
                    gpu._superQ(d, qo)
                    val = d["likelihood"](d, p if fixed else po, qo)
                    test.assertTrue(kernels.scoreImproves(val, L))
                    seen.append(mixed)
                    return val, first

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
                test.assertEqual(
                    (res["iter"], res["status"], res["conv"]), (limit, "iteration limit", False)
                )
                test.assertAlmostEqual(res["like"], kernels.loglike(G, p, q), places=8)
                assertValid(p, q)
                if fixed:
                    np.testing.assert_array_equal(p, P)
                if y is not None:
                    np.testing.assert_allclose(q[y > 0], pinned, atol=1e-15, rtol=0.0)


### Exercise a real backend with conservative SQP steps
def checkWindow(test, cuda=False):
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
                    test.assertEqual((res["iter"], res["status"]), (limit + 1, "iteration limit"))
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
def checkQn(test, cp=None):
    cuda = cp is not None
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
                    val, first = gpu._gpuEmProposal(
                        d, d["P"], d["Q"], p1, p2, q1, q2, L, fixed, 1e-3
                    )
                tiny = d["likelihood"](d, d["P"] if fixed else p1, q1)
                po, qo = P if fixed else p2.get(), q2.get()
            else:
                p1, p2 = np.empty_like(P), np.empty_like(P)
                q1, q2, t = np.empty_like(q), np.empty_like(q), np.zeros_like(q)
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


### Ensure a stationary EM map still allows convergence at the existing boundary
def checkStationary(test, cuda=False):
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


### Hold roundoff retreats without accepting scratch or bypassing real EM
def checkRoundoff(test, cuda=False):
    called, G, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
    win = defaults.LIKELIHOOD_CONVERGENCE_WINDOW
    module = gpu if cuda else functions
    for X in (packGenotypes(called), G):
        gl = kernels.isLikelihood(X)
        a, b = emMap(X, P, Q)
        test.assertGreater(kernels.loglike(X, a, b) - kernels.loglike(X, P, Q), 1e-3)
        for kind in ("roundoff", "retreat", "nan"):
            with test.subTest(cuda=cuda, gl=gl, rejected=kind):
                p, q, log, saved = P.copy(), Q.copy(), [], []
                first = True

                def rejected(L, p, q, p1, p2, q1, q2):
                    p1.fill(0.17)
                    p2.fill(0.83)
                    q1[:] = q[:, ::-1]
                    q2.fill(1.0 / q.shape[1])
                    val = np.nextafter(L, -np.inf) if kind == "roundoff" else L - 1.0
                    return np.nan if kind == "nan" else val

                def candidate(p, q, p1, p2, q1, q2, L, like):
                    nonlocal first
                    if first:
                        first = False
                        if cuda:
                            p1.set(a)
                            q1.set(b)
                        else:
                            p1[:], q1[:] = a, b
                        return like(p1, q1), True
                    return rejected(L, p, q, p1, p2, q1, q2), True

                def cpuStep(g, p, q, p1, p2, q1, q2, *args):
                    like, L = (args[1], args[2]) if gl else (args[2], args[3])
                    return candidate(p, q, p1, p2, q1, q2, L, lambda p, q: like(g, p, q))

                def cpuEm(g, p, q, p1, p2, q1, q2, t, like, L, *args):
                    return rejected(L, p, q, p1, p2, q1, q2), True

                def cudaStep(cp, d, p, q, p1, p2, q1, q2, z, L, *args):
                    return candidate(p, q, p1, p2, q1, q2, L, lambda p, q: d["likelihood"](d, p, q))

                def cudaEm(d, g, host, p, q, p1, p2, q1, q2, L, *args):
                    return rejected(L, p, q, p1, p2, q1, q2), True

                def save(p, q, L, it):
                    test.assertAlmostEqual(L, kernels.loglike(X, p, q), places=8)
                    saved.append((p.copy(), q.copy(), L, it))

                limit = 2 * win + 2 if gl else 5
                runner = module.likelihoodRun if gl else module.sqpRun
                prop = (
                    "_sqpProposal" if cuda else "_likelihoodSqpCandidate" if gl else "_sqpCandidate"
                )
                em = "_emProposal" if cuda else "_emCandidate"
                run = {
                    "iter": limit,
                    "tole": 1e-3 / kernels.stoppingCount(X, np.full(13, 62.0)),
                    "check": 100,
                    "quiet": True,
                    "save": save,
                    "log": log.append,
                }
                with (
                    patch.object(module, prop, side_effect=cudaStep if cuda else cpuStep),
                    patch.object(module, em, side_effect=cudaEm if cuda else cpuEm),
                    patch.object(defaults, "CHECKPOINT_INTERVAL", 1),
                ):
                    res = runner(X, p, q, np.full(13, 62.0), None, run)
                gains = 0
                for prev, now in zip(saved, saved[1:]):
                    test.assertGreaterEqual(now[2], prev[2])
                    if kernels.scoreImproves(now[2], prev[2]):
                        gains += 1
                        u, v = emMap(X, *prev[:2])
                        np.testing.assert_allclose(now[0], u, atol=2e-12, rtol=0.0)
                        np.testing.assert_allclose(now[1], v, atol=2e-12, rtol=0.0)
                    else:
                        np.testing.assert_array_equal(now[0], prev[0])
                        np.testing.assert_array_equal(now[1], prev[1])
                if kind == "roundoff":
                    test.assertEqual(res["conv"], not gl)
                    test.assertEqual(res["status"], "iteration limit" if gl else "converged")
                    rescues = sum("accepted final EM improvement" in x for x in log)
                    test.assertEqual(gains, 1 + rescues)
                    if gl:
                        test.assertGreater(rescues, 0)
                        test.assertEqual(res["iter"], limit)
                    else:
                        test.assertEqual(gains, 1)
                else:
                    test.assertFalse(res["conv"])
                    test.assertEqual(
                        res["status"],
                        "stalled optimization" if kind == "retreat" else "numerical failure",
                    )
                    test.assertEqual((res["iter"], gains), (2, 1))
                np.testing.assert_array_equal(p, saved[-1][0])
                np.testing.assert_array_equal(q, saved[-1][1])
                test.assertEqual(res["like"], saved[-1][2])


### Test CPU convergence, mixed precision policies, and scalar acceleration
class ConvergenceTest(unittest.TestCase):
    def test_roundoff_rejections_preserve_state_and_em_checks(self):
        checkRoundoff(self)

    def test_small_sqp_and_zal_gains_check_base_and_em_progress(self):
        checkFinalRescue(self)
        checkZalConvergence(self)

    def test_cpu_mixed_default_policy(self):
        small = packGenotypes(np.ones((64, 64), dtype=np.uint8))
        large = packGenotypes(np.ones((1024, 1024), dtype=np.uint8))
        L = np.broadcast_to(np.array([0.2, 0.5, 0.3], dtype=np.float32), (1024, 1024, 3)).copy()
        gl_large = kernels.likelihoodData(L)
        for K in (2, 16, 24):
            p_lg, q_lg = np.empty((1024, K)), np.empty((1024, K))
            p_sm, q_sm = np.empty((64, K)), np.empty((64, K))
            with self.subTest(K=K):
                self.assertFalse(functions._cpuMixed(small, p_sm, q_sm, 10, 0, False))
                self.assertTrue(functions._cpuMixed(large, p_lg, q_lg, 10, 0, False))
                self.assertTrue(functions._cpuMixed(gl_large, p_lg, q_lg, 10, 0, False))
                self.assertTrue(functions._cpuMixed(large, p_lg, q_lg, 2, 0, True))
                self.assertFalse(
                    functions._cpuMixed(
                        large, p_lg, q_lg, defaults.GPU_SQP_EXACT_POLISH_ITERATIONS, 0, False
                    )
                )
                self.assertFalse(functions._cpuMixed(large, p_lg, q_lg, 10, 1, False))
                self.assertTrue(
                    functions._cpuMixed(kernels.foldView(large, 0, 2, 1), p_lg, q_lg, 10, 0, False)
                )
        self.assertFalse(
            functions._cpuMixed(large, np.empty((1024, 1)), np.empty((1024, 1)), 10, 0, False)
        )

    def test_mixed_fits_retry_or_polish_in_float64(self):
        m, n = 1024, 1025
        win = defaults.LIKELIHOOD_CONVERGENCE_WINDOW
        L_arr = np.broadcast_to(np.array([0.2, 0.5, 0.3], dtype=np.float32), (m, n, 3)).copy()
        datasets = (
            (False, packGenotypes(np.ones((m, n), dtype=np.uint8)), 5, 10),
            (True, kernels.likelihoodData(L_arr), 15, 20),
        )
        P, Q, nr = np.full((m, 2), 0.5), np.full((n, 2), 0.5), np.full(n, 2.0 * m)
        for gl, G, iters, check in datasets:
            run = {"iter": iters, "tole": 1e-6, "check": check, "quiet": True}
            for reject in (False, True):
                seen = []

                def proposal(g, p, q, p1, p2, q1, q2, s, *args):
                    mixed = s.get("mixed", False)
                    seen.append(mixed)
                    if gl:
                        L0 = args[1]
                        if mixed:
                            s["base_src"] = g, p, q, None, (-1, 1, 0)
                            s["Z"]["n"], s["Z"]["i"] = 3, 2
                        else:
                            self.assertNotIn("base_src", s)
                            if len(seen) == 2:
                                self.assertEqual((s["Z"]["n"], s["Z"]["i"]), (0, 0))
                        delta = -1 if mixed and reject else 0.1
                    else:
                        z, L0 = args[0], args[2]
                        if mixed:
                            s["src"] = g, p, q, (-1, 1, 0)
                            z["n"], z["i"] = 3, 2
                        else:
                            self.assertNotIn("src", s)
                            self.assertEqual((z["n"], z["i"]), (0, 0))
                        delta = -1 if mixed and reject else 0.25
                    np.copyto(p1, p)
                    np.copyto(q1, q)
                    return L0 + delta, True

                with self.subTest(gl=gl, reject=reject):
                    if gl:
                        with (
                            patch.object(
                                functions, "_likelihoodSqpCandidate", side_effect=proposal
                            ),
                            patch.object(kernels, "accelP", side_effect=lambda *a: None),
                            patch.object(
                                kernels, "accelQ", side_effect=lambda q, q1, _t: np.copyto(q1, q)
                            ),
                            patch.object(kernels, "loglike", return_value=-10.0),
                        ):
                            res = functions.likelihoodRun(G, P, Q, nr, None, run, L0=-10.0)
                        self.assertEqual(seen, [True] + [False] * win)
                        self.assertEqual(res["status"], "converged")
                        self.assertEqual(res["iter"], win if reject else win + 1)
                    else:
                        with (
                            patch.object(functions, "_sqpCandidate", side_effect=proposal),
                            patch.object(
                                functions, "_emCandidate", return_value=(-10.0, True)
                            ) as em,
                        ):
                            res = functions.sqpRun(G, P, Q, nr, None, run, L0=-10.0)
                        self.assertEqual(seen, [True, False, False])
                        self.assertEqual(res["status"], "converged")
                        self.assertEqual(res["iter"], 2 if reject else 3)
                        em.assert_called_once()

    def test_mixed_subsets_hand_off_without_float64_retry(self):
        m, n = 1024, 1025
        L_arr = np.broadcast_to(np.array([0.2, 0.5, 0.3], dtype=np.float32), (m, n, 3)).copy()
        P, Q, nr = np.full((m, 2), 0.5), np.full((n, 2), 0.5), np.full(n, 2.0 * m)
        run = {"iter": 2, "tole": 1e-6, "check": 10, "quiet": True}
        for gl, G in (
            (False, packGenotypes(np.ones((m, n), dtype=np.uint8))),
            (True, kernels.likelihoodData(L_arr)),
        ):
            name = "_likelihoodSqpCandidate" if gl else "_sqpCandidate"
            runner = functions.likelihoodRun if gl else functions.sqpRun
            for reject in (False, True):
                seen = []

                def proposal(g, p, q, p1, p2, q1, q2, s, *args):
                    seen.append(s.get("mixed", False))
                    L0 = args[1] if gl else args[2]
                    np.copyto(p1, p)
                    np.copyto(q1, q)
                    delta = 5.0 if len(seen) == 1 else (-0.1 if reject else 0.25)
                    return L0 + delta, True

                with (
                    self.subTest(gl=gl, reject=reject),
                    patch.object(functions, name, side_effect=proposal),
                    patch.object(functions, "_emCandidate", return_value=(-10.0, True)) as em,
                ):
                    res = runner(G, P, Q, nr, None, run, L0=-10.0, subset=True)
                self.assertEqual(seen, [True, True])
                self.assertEqual((res["status"], res["iter"]), ("subset handoff", 2))
                em.assert_not_called()

    def test_called_em_rescue_restarts_zal_and_handles_nonfinite_confirmation(self):
        G_raw, _, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
        G = packGenotypes(G_raw)
        seen = []

        def stalled(g, p, q, p1, p2, q1, q2, s, z, like, L, *args):
            seen.append((z["n"], z["i"]))
            z["n"], z["i"] = 3, 2
            return L - 1.0, True

        p0, q0 = P.copy(), Q.copy()
        with patch.object(functions, "_sqpCandidate", side_effect=stalled):
            res = functions.sqpRun(
                G,
                p0,
                q0,
                np.full(13, 62.0),
                None,
                {"iter": 2, "tole": 0.0, "check": 10, "quiet": True},
            )
        self.assertEqual(seen, [(0, 0), (0, 0)])
        self.assertEqual(res["status"], "iteration limit")
        self.assertAlmostEqual(res["like"], kernels.loglike(G, p0, q0), places=10)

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
                self.assertEqual(
                    (res["conv"], res["status"], res["iter"]), (False, "numerical failure", 1)
                )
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
        called = packGenotypes(called)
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
                            return (1.0 if calls == 1 else rejected), True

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

    def test_exact_fixed_point_converges_when_em_clamp_retreats(self):
        rng = np.random.default_rng(77)
        M, N, K = 80, 24, 4
        P = rng.uniform(0.05, 0.95, (M, K))
        Q_true = np.zeros((N, K))
        Q_true[np.arange(N), np.arange(N) % K] = 1.0
        geno = rng.binomial(2, np.clip(P @ Q_true.T, 1e-6, 1 - 1e-6)).astype(np.uint8)
        G = packGenotypes(geno)
        q_nrm = np.full(N, 2.0 * M)
        Q = rng.dirichlet(np.ones(K), N)
        res = functions.sqpRun(
            G,
            P.copy(),
            Q,
            q_nrm,
            None,
            {"iter": 50, "tole": 1e-9, "check": 50, "quiet": True},
            fixed=True,
        )
        self.assertTrue(res["conv"])
        self.assertEqual(res["status"], "converged")

        # Simulated exact SQP fixed point (L1 within ULP of L) + EM boundary retreat converges
        q0 = Q.copy()
        L0 = kernels.loglike(G, P, q0)

        def sqpFixed(g, p, q, p1, p2, q1, q2, *args):
            np.copyto(q1, q)
            return np.nextafter(L0, -np.inf), True

        def emRetreat(g, p, q, p1, p2, q1, q2, *args):
            q1.fill(1.0 / K)
            return L0 - 1e-3, True

        with (
            patch.object(functions, "_sqpCandidate", side_effect=sqpFixed),
            patch.object(functions, "_emCandidate", side_effect=emRetreat),
        ):
            r2 = functions.sqpRun(
                G,
                P.copy(),
                q0,
                q_nrm,
                None,
                {"iter": 10, "tole": 1e-9, "check": 50, "quiet": True},
                L0=L0,
                fixed=True,
            )
        self.assertTrue(r2["conv"])
        self.assertEqual(r2["status"], "converged")
        self.assertEqual(r2["iter"], 1)
        self.assertEqual(r2["like"], L0)
        np.testing.assert_array_equal(q0, Q)


### Require native CUDA kernels for convergence regressions
class CudaConvergenceTest(unittest.TestCase):
    def test_roundoff_rejections_preserve_state_and_em_checks(self):
        with cudaSession():
            checkRoundoff(self, cuda=True)

    def test_small_sqp_mixed_and_zal_gains_trigger_polish_and_rescue(self):
        with cudaSession():
            checkFinalRescue(self, cuda=True)
            checkMixedPolish(self)
            checkZalConvergence(self, cuda=True)

    def test_productive_sqp_keeps_float32_until_final_refinement(self):
        with cudaSession():
            checkAdaptive(self)

    def test_independent_em_resets_the_window_and_preserves_the_limit(self):
        with cudaSession():
            checkWindow(self, cuda=True)

    def test_small_qn_gain_cannot_hide_base_em_progress(self):
        with cudaSession() as cp:
            checkQn(self, cp=cp)

    def test_stationary_em_allows_convergence(self):
        with cudaSession():
            checkStationary(self, cuda=True)

    def test_cpu_em_rescue_compares_small_qn_gains_with_the_base_map(self):
        with cudaSession() as cp:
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

    def test_exact_fixed_point_converges_when_em_clamp_retreats(self):
        with cudaSession():
            rng = np.random.default_rng(77)
            M, N, K = 80, 24, 4
            P = rng.uniform(0.05, 0.95, (M, K))
            Q_true = np.zeros((N, K))
            Q_true[np.arange(N), np.arange(N) % K] = 1.0
            geno = rng.binomial(2, np.clip(P @ Q_true.T, 1e-6, 1 - 1e-6)).astype(np.uint8)
            G = packGenotypes(geno)
            q_nrm = np.full(N, 2.0 * M)
            Q = rng.dirichlet(np.ones(K), N)
            res = gpu.sqpRun(
                G,
                P.copy(),
                Q,
                q_nrm,
                None,
                {"iter": 50, "tole": 1e-9, "check": 50, "quiet": True},
                fixed=True,
            )
            self.assertTrue(res["conv"])
            self.assertEqual(res["status"], "converged")

            q0 = Q.copy()
            L0 = kernels.loglike(G, P, q0)

            def sqpFixed(cp, d, p, q, p1, p2, q1, q2, *args):
                cp.copyto(q1, q)
                return np.nextafter(L0, -np.inf), True

            def emRetreat(d, g, host, p, q, p1, p2, q1, q2, *args):
                q1.fill(1.0 / K)
                return L0 - 1e-3, True

            with (
                patch.object(gpu, "_sqpProposal", side_effect=sqpFixed),
                patch.object(gpu, "_emProposal", side_effect=emRetreat),
            ):
                r2 = gpu.sqpRun(
                    G,
                    P.copy(),
                    q0,
                    q_nrm,
                    None,
                    {"iter": 10, "tole": 1e-9, "check": 50, "quiet": True},
                    L0=L0,
                    fixed=True,
                )
            self.assertTrue(r2["conv"])
            self.assertEqual(r2["status"], "converged")
            self.assertEqual(r2["iter"], 1)
            self.assertEqual(r2["like"], L0)
            np.testing.assert_array_equal(q0, Q)


if __name__ == "__main__":
    unittest.main()
