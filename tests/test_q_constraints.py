"""Boundary and dispatch regressions for the called-genotype default profile."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import assertValid, loadCupy, makeFixture, packGenotypes, referenceEmMap

from fastmixture2 import defaults, functions, gpu, kernels, shared, svd, utils
from fastmixture2.main import buildParser


### Exercise zero, negative, overflowing and pure-ancestry rows
def boundaryRows(k):
    return np.vstack((np.zeros(k), -np.ones(k), np.linspace(-2, 3, k), np.eye(k)))


### Independently constrain rows in NumPy
def normalize(q):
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


### Make a valid but needlessly conservative acceleration proposal
def weakZal(p, q, p1, p2, q1, q2, *_args):
    p1[:] = p + 1e-6 * (p2 - p)
    q1[:] = q + 1e-6 * (q2 - q)
    return True


### A tiny acceleration gain must not stop a productive SQP iteration
def checkZalConvergence(test, cuda=False):
    m, n, _, g, p0, q0, _ = makeFixture()
    g = packGenotypes(g) if cuda else g
    module = gpu if cuda else functions
    proposal = (lambda _cp, *args: weakZal(*args)) if cuda else weakZal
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


### A small mixed gain starts exact polish; productive exact steps continue
def checkMixedPolish(test, cuda=False):
    m, n, _, g, p0, q0, _ = makeFixture()
    g = packGenotypes(g)
    module = gpu if cuda else functions
    for fixed in (False, True):
        for gains in ((0.25, 0.25, 0.25), (0.25, 0.25, 2.0, 0.25)):
            p, q = p0.copy(), q0.copy()
            modes, log = [], []

            def advance(p, q, p2, q2, L, mixed):
                if not fixed:
                    p2[:] = p
                q2[:] = q
                gain = gains[min(len(modes), len(gains) - 1)]
                modes.append(mixed)
                return L + gain

            def candidate(
                _g,
                p,
                q,
                _p1,
                p2,
                _q1,
                q2,
                _s,
                _z,
                _like,
                L,
                _fixed,
                _y,
                p32=False,
                q32=False,
                **_kwargs,
            ):
                L = advance(p, q, p2, q2, L, p32 or q32)
                return p if fixed else p2, q2, L

            def proposal(_cp, _d, p, q, _p1, p2, _q1, q2, _z, L, mixed, _fixed):
                return advance(p, q, p2, q2, L, mixed), False

            name = "_sqpProposal" if cuda else "_sqpCandidate"
            with (
                patch.object(defaults, "FULL_MAP_CROSSOVER", 0),
                patch.object(module, name, side_effect=proposal if cuda else candidate),
            ):
                result = module.sqpRun(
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


### A conservative SQP step must not hide a productive independent EM map
def checkFinalRescue(test, cuda=False):
    m, n, _, g, p0, q0, _ = makeFixture()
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
            return p if fixed else p2, q2, Ls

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
    return normalize(out)


### Check CPU constraints and input-specific defaults
class QConstraintsTest(unittest.TestCase):
    def test_small_sqp_gain_checks_independent_em_progress(self):
        checkFinalRescue(self)

    def test_small_mixed_gain_starts_exact_polish(self):
        checkMixedPolish(self)

    def test_small_zal_gain_cannot_hide_base_sqp_progress(self):
        checkZalConvergence(self)

    def test_sqp_recovers_from_ill_conditioned_boundary(self):
        g, p, q = rankFixture()
        out = np.empty_like(q)
        functions.sqpMap(g, p, q, None, out, functions.sqpState(np.empty((0, 5)), q, fixed=True))
        assertValid(p, out)
        self.assertGreater(kernels.loglikeMissing(g, p, out), kernels.loglikeMissing(g, p, q) + 0.1)

    def test_sqp_boundary_pivots_are_invariant_to_marker_replication(self):
        g, p, q = curvedFixture()
        expected = referenceQStep(g, p, q)
        state = functions.sqpState(np.empty((0, 3)), q, fixed=True)
        self.assertGreater(expected[0, 1], 1e-5)
        p = np.tile(p, (1000, 1))
        g = np.tile(g, (1000, 1))
        for geno in (g, packGenotypes(g)):
            out = np.empty_like(q)
            functions.sqpMap(geno, p, q, None, out, state)
            np.testing.assert_allclose(out, expected, atol=1e-10, rtol=0.0)
            self.assertGreater(
                kernels.loglikeMissing(geno, p, out), kernels.loglikeMissing(geno, p, q)
            )

    def test_als_clips_boundary_rows_and_preserves_likelihood_map(self):
        for k in (2, 3, 5, 7, 16, 128):
            with self.subTest(K=k):
                rows = boundaryRows(k).astype(np.float32)
                q = rows.copy()
                svd.projectQ(q)

                # NumPy and native float32 reductions can round differently
                np.testing.assert_allclose(
                    q, normalize(rows), atol=4 * np.finfo(np.float32).eps, rtol=0.0
                )
                p, q = utils._finishALS(rows, rows)
                assertValid(p, q)
                np.testing.assert_allclose(q, normalize(rows.astype(float)), atol=1e-15)
                np.testing.assert_allclose(q[3:], normalize(np.eye(k)), atol=1e-15)
                self.assertTrue(np.all((q > 0.0) & (q < 1.0)))

                p, q = utils._finishALS(rows, q, gl=True)
                assertValid(p, q)
                self.assertTrue(np.all(q >= 1e-5))

    def test_em_and_qn_move_boundary_ancestry_into_the_interior(self):
        m, n, k, g, p, q, _ = makeFixture()
        q[:k] = np.eye(k)
        g[::13, ::7] = 9
        p_ref, q_ref = referenceEmMap(g, p, q)
        for geno in (g, packGenotypes(g)):
            p1, p2 = np.empty_like(p), np.empty_like(p)
            q1, q2 = np.empty_like(q), np.empty_like(q)
            t = np.zeros_like(q)
            kernels.accelP(geno, p, p1, q, t)
            kernels.accelQ(q, q1, t, m)
            np.testing.assert_allclose(p1, p_ref, atol=3e-12, rtol=3e-12)
            np.testing.assert_allclose(q1, q_ref, atol=3e-12, rtol=3e-12)
            self.assertFalse(np.any(t))
            p0, q0 = p.copy(), q.copy()
            functions.quasi(geno, p0, q0, t, p1, p2, q1, q2, None)
            assertValid(p0, q0)
            self.assertTrue(np.all((q0 > 0.0) & (q0 < 1.0)))

    def test_empty_em_and_qn_rows_become_uniform(self):
        q = np.full((4, 3), 1 / 3)
        q1, q2 = np.zeros_like(q), np.zeros_like(q)
        t = np.zeros_like(q)
        kernels.accelQ(q, q1, t, 10)
        np.testing.assert_array_equal(q1, q)
        q1.fill(0.0)
        kernels.extrapolateQ(q, q1, q2)
        np.testing.assert_array_equal(q1, q)
        q1.fill(0.0)
        kernels.jumpQ(q, q1, q2)
        np.testing.assert_array_equal(q, np.full_like(q, 1 / 3))

    def test_zal_clips_upper_boundary_and_recovers_empty_rows(self):
        for k in (3, 5, 7, 16):
            rows = boundaryRows(k)
            v = np.full((1, rows.size), 0.25, dtype=np.float32)
            a = np.ones(1, dtype=np.float32)
            out = rows.copy()
            shared.zalCorrectQ(v, out, a)
            np.testing.assert_allclose(out, normalize(rows - 0.25), atol=1e-15, rtol=0.0)

    def test_called_cpu_default_skips_eligible_warmup(self):
        m, n, k, g, p, q, _ = makeFixture()
        run = {"iter": 1, "tole": 0.0, "hybrid_min_block_markers": 1, "quiet": True}
        for fixed in (False, True):
            with (
                patch.object(functions, "qBatQuasi" if fixed else "batQuasi") as warm,
                patch.object(functions, "sqpRun", return_value={"like": 0.0}) as fit,
            ):
                functions.hybridRun(g, p, q, np.full(n, 2.0 * m), None, None, run, fixed=fixed)
            warm.assert_not_called()
            fit.assert_called_once()
            self.assertIsNone(fit.call_args.kwargs["L0"])

    def test_called_cuda_default_skips_eligible_warmup(self):
        # Early return must precede any device operations or marker-window maps.
        d = {"M": 100_000, "mode": "resident"}
        for fixed in (False, True):
            result = gpu._miniBatchWarm(np, d, *([None] * 9), 123.0, {}, fixed=fixed)
            self.assertEqual(result, 123.0)
        self.assertEqual(defaults.hybridWarmIterations(gl=True), 2)
        self.assertEqual(defaults.hybridWarmIterations(), 0)

    def test_cli_resolves_tolerance_and_keeps_explicit_overrides(self):
        for inp in ("--bfile", "--beagle"):
            for device in ([], ["--gpu"]):
                args = [inp, "panel", "--K", "3", *device]
                self.assertEqual(buildParser().parse_args(args).tole, 1e-9)
                for value in ("0", "1e-7", "1e-12"):
                    cfg = buildParser().parse_args([*args, "--tole", value])
                    self.assertEqual(cfg.tole, float(value))


### Check CUDA constraints against CPU and independent references
class CudaQConstraintsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cp = loadCupy()

    def test_small_sqp_gain_checks_independent_em_progress(self):
        checkFinalRescue(self, cuda=True)

    def test_small_mixed_gain_starts_exact_polish(self):
        checkMixedPolish(self, cuda=True)

    def test_small_zal_gain_cannot_hide_base_sqp_progress(self):
        checkZalConvergence(self, cuda=True)

    def test_sqp_recovers_from_ill_conditioned_boundary(self):
        cp = self.cp
        g, p, q = rankFixture()
        d = gpu._residentBackend(cp, np, packGenotypes(g), p, q)
        out = cp.empty_like(d["Q"])
        gpu._residentQMap(d, d["P"], d["Q"], out)
        out = out.get()
        assertValid(p, out)
        self.assertGreater(kernels.loglikeMissing(g, p, out), kernels.loglikeMissing(g, p, q) + 0.1)

    def test_sqp_boundary_pivots_are_invariant_to_marker_replication(self):
        cp = self.cp
        g, p, q = curvedFixture()
        expected = referenceQStep(g, p, q)
        self.assertGreater(expected[0, 1], 1e-5)
        p = np.tile(p, (1000, 1))
        d = gpu._residentBackend(cp, np, packGenotypes(np.tile(g, (1000, 1))), p, q)
        out = cp.empty_like(d["Q"])
        gpu._residentQMap(d, d["P"], d["Q"], out)
        np.testing.assert_allclose(out.get(), expected, atol=1e-10, rtol=0.0)

    def test_zal_boundary_rows_match_cpu(self):
        cp = self.cp
        for k in (3, 5, 7, 16):
            rows = boundaryRows(k)
            v = np.full((1, rows.size), 0.25, dtype=np.float32)
            a = np.ones(1, dtype=np.float32)
            x = cp.asarray(rows)
            gpu._zalCorrect(cp, x, cp.asarray(v), cp.asarray(a), nrm=True)
            np.testing.assert_allclose(x.get(), normalize(rows - 0.25), atol=1e-15, rtol=0.0)

    def test_sqp_boundary_ancestry_matches_cpu_and_respects_likelihood(self):
        cp = self.cp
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
