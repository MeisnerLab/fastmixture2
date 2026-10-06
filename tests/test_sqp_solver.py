"""Independent quadratic references for large ancestry models."""

__author__ = "Jonas Meisner"

import unittest

import numpy as np
from helpers import packGenotypes
from scipy.optimize import minimize

from fastmixture2 import functions, sqp


### Apply a native row solve and retain its reported quadratic
def update(g, p, q, q_side, gl=False):
    k = q.shape[1]
    out = np.empty_like(q if q_side else p)
    h = np.empty((out.shape[0], k, k))
    grad = np.empty_like(out)
    if gl:
        x = np.eye(3, dtype=np.float32)[np.minimum(g, 2)]
        x[g == 9] = np.float32(1 / 3)
        if q_side:
            sqp.updateLikelihoodQ(x, q, out, p, h, grad, functions.simplexBasis(k), 0.02)
        else:
            sqp.updateLikelihoodP(x, q, p, out, h, grad, 0.02)
    else:
        b = packGenotypes(g)["data"]
        if q_side:
            sqp.updateQPackedFold(
                b, q, out, p, h, grad, functions.simplexBasis(k), q.shape[0], 0, -1, 1, 0
            )
        else:
            sqp.updatePPackedFold(b, q, p, out, h, grad, q.shape[0], 0, -1, 1, 0)
    return out, h, grad


### Project a row onto the simplex with a component floor
def simplex(x):
    z = x - 1e-5
    u = np.sort(z)[::-1]
    c = np.cumsum(u) - (1.0 - x.size * 1e-5)
    n = np.flatnonzero(u > c / np.arange(1, x.size + 1))[-1] + 1
    return np.maximum(z - c[n - 1] / n, 0.0) + 1e-5


### Apply the existing final projection and likelihood trust limit
def constrain(x, target, q_side, gl):
    target = simplex(target) if q_side and gl else np.clip(target, 1e-5, 1.0 - 1e-5)
    if q_side and not gl:
        return target / target.sum()
    if gl:
        a = min(1.0, 0.02 / max(float(np.max(np.abs(target - x))), 1e-300))
        target = x + a * (target - x)
        target = simplex(target) if q_side else np.clip(target, 1e-5, 1.0 - 1e-5)
    return target


### Solve a coupled simplex quadratic independently with SLSQP
def reference(x, h, g):
    k = x.size
    b = np.eye(k) - np.full((k, k), 1.0 / k)
    h = b @ h @ b
    g = g - g.mean()
    scale = np.trace(h) / k
    h, g = h / scale, g / scale

    def value(z):
        d = z - x
        return 0.5 * d @ h @ d - g @ d

    result = minimize(
        value,
        x.copy(),
        jac=lambda z: h @ (z - x) - g,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda z: z.sum() - 1.0, "jac": lambda z: np.ones(k)},
        options={"ftol": 1e-13, "maxiter": 300},
    )
    if not result.success:
        raise AssertionError(result.message)
    return result.x


class SqpSolverTest(unittest.TestCase):
    def test_positive_curvature_matches_float64_linear_systems(self):
        for k in (64, 128):
            for q_side in (False, True):
                if q_side:
                    p = 0.5 + 0.2 * (np.eye(k) - 1.0 / k)
                    q = np.full((1, k), 1.0 / k)
                    q[0] += 0.001 * np.where(np.arange(k) % 2, -1.0, 1.0)
                    g = np.ones((k, 1), np.uint8)
                else:
                    q = 0.6 * np.eye(k) + 0.4 / k
                    p = np.full((1, k), 0.5)
                    p[0] += 0.04 * np.where(np.arange(k) % 2, -1.0, 1.0)
                    g = np.ones((1, k), np.uint8)
                x = q[0] if q_side else p[0]
                for gl in (False, True):
                    with self.subTest(K=k, q_side=q_side, gl=gl):
                        out, h, grad = update(g, p, q, q_side, gl)
                        np.linalg.cholesky(h[0])
                        if q_side:
                            a = np.empty((k + 1, k + 1))
                            a[:k, :k], a[:k, k], a[k, :k], a[k, k] = h[0], 1.0, 1.0, 0.0
                            rhs = np.append(grad[0], 1.0 - x.sum())
                            d = np.linalg.solve(a, rhs)[:k]
                        else:
                            d = np.linalg.solve(h[0], grad[0])
                        raw = x + d
                        self.assertTrue(np.all((raw > 1e-5) & (raw < 1.0 - 1e-5)))
                        expected = constrain(x, raw, q_side, gl)
                        np.testing.assert_allclose(out[0], expected, atol=2e-10, rtol=2e-10)
                        if gl:
                            self.assertLessEqual(np.max(np.abs(out[0] - x)), 0.02 + 1e-12)

    def test_box_boundaries_and_empty_rows_match_separable_quadratics(self):
        for k in (63, 64, 128):
            q = np.vstack((np.eye(k), np.eye(k)))
            p = np.vstack((np.linspace(0.2, 0.8, k), np.linspace(0.02, 0.98, k), np.full(k, 0.3)))
            g = np.empty((3, 2 * k), np.uint8)
            g[0] = 1
            g[1] = np.tile(np.where(np.arange(k) % 2, 2, 0), 2)
            g[2] = 9
            for gl in (False, True):
                with self.subTest(K=k, gl=gl):
                    out, h, grad = update(g, p, q, False, gl)
                    for j in range(p.shape[0]):
                        diag = np.diag(h[j])
                        np.testing.assert_array_equal(h[j], np.diag(diag))
                        d = np.divide(grad[j], diag, out=np.zeros(k), where=diag > 0.0)
                        raw = np.clip(p[j] + d, 0.0, 1.0)
                        expected = constrain(p[j], raw, False, gl)
                        np.testing.assert_allclose(out[j], expected, atol=2e-12, rtol=2e-12)
                    np.testing.assert_array_equal(out[2], p[2])
                    if not gl:
                        self.assertTrue(np.any(out[1] == 1e-5))
                        self.assertTrue(np.any(out[1] == 1.0 - 1e-5))

    def test_simplex_boundaries_match_a_float64_quadratic_reference(self):
        for k in (64, 128):
            p = np.full((k, k), 0.25) + 0.5 * np.eye(k)
            q = np.full((2, k), 1.0 / k)
            q[1] = 0.0
            q[1, 0] = 1.0
            g = np.tile((np.arange(k) % 3).astype(np.uint8)[:, None], (1, 2))
            out, h, grad = update(g, p, q, True)
            raw = [reference(x, a, b) for x, a, b in zip(q, h, grad, strict=True)]
            self.assertTrue(any(np.any(z < 1e-7) for z in raw))
            for gl in (False, True):
                with self.subTest(K=k, gl=gl):
                    if gl:
                        out, hg, gg = update(g, p, q, True, True)
                        np.testing.assert_allclose(hg, h, atol=2e-10, rtol=2e-12)
                        np.testing.assert_allclose(gg, grad, atol=2e-10, rtol=2e-12)
                    for x, z, actual in zip(q, raw, out, strict=True):
                        expected = constrain(x, z, True, gl)
                        np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=2e-6)
                        self.assertAlmostEqual(actual.sum(), 1.0, places=12)
                        self.assertGreaterEqual(actual.min(), 0.0)

    def test_signed_negative_curvature_with_nonzero_score_preserves_state(self):
        for k in (64, 128):
            for q_side in (False, True):
                if q_side:
                    p = 0.5 + 0.2 * (np.eye(k) - 1.0 / k)
                    q = np.full((1, k), 1.0 / k)
                    q[0] += 0.001 * np.where(np.arange(k) % 2, -1.0, 1.0)
                    shape = k, 1
                else:
                    p = np.linspace(0.38, 0.42, k)[None]
                    q = np.eye(k)
                    shape = 1, k
                lks = np.empty((*shape, 3), np.float32)
                lks[:] = [0.49, 0.02, 0.49]
                x = q if q_side else p
                out, h, grad = np.empty_like(x), np.empty((1, k, k)), np.empty_like(x)
                with self.subTest(K=k, q_side=q_side):
                    if q_side:
                        sqp.updateLikelihoodQ(
                            lks, q, out, p, h, grad, functions.simplexBasis(k), 0.02
                        )
                    else:
                        sqp.updateLikelihoodP(lks, q, p, out, h, grad, 0.02)
                    self.assertLess(np.linalg.eigvalsh(h[0])[-1], 0.0)
                    self.assertGreater(np.max(np.abs(grad)), 1e-7)
                    np.testing.assert_allclose(out, x, atol=2e-14, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
