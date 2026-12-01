"""Independent quadratic references for CPU and CUDA ancestry updates."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import calledToLikelihood, cpuSqp, cudaSession, packGenotypes
from scipy.optimize import minimize

from fastmixture2 import gpu, kernels


### Apply a native row solve and retain its reported quadratic
def update(g, p, q, q_side, gl=False):
    k = q.shape[1]
    out = np.empty_like(q if q_side else p)
    h = np.empty((out.shape[0], k, k))
    grad = np.empty_like(out)
    x = calledToLikelihood(g) if gl else packGenotypes(g)["data"]
    cpuSqp(x, p, q, out, h, grad, q_side, gl)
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


### Compile the original sequential tableau solver as a reference
def cudaReference(cp, k, gl):
    src = gpu._CUDA_SOURCE + (gpu._LIKELIHOOD_CUDA_SOURCE if gl else "")
    src += (
        gpu._TILED_CUDA_SOURCE.replace("#if FM_K <= 74\n", "#if 0\n")
        .replace("#if FM_K >= 16\n", "#if 0\n")
        .replace("#if FM_K >= 8\n", "#if 0\n")
    )
    mod = cp.RawModule(code=gpu._kernelSource(src, k, 128, gl), options=("--std=c++17",))
    return mod.get_function("tile_solve")


### Launch the shared row solver with packed float64 curvature
def cudaSolve(cp, fn, x, h, g, eq):
    n, k = x.shape
    xd, gd = cp.asarray(x), cp.asarray(g)
    hd = cp.asarray(h[:, *np.triu_indices(k)], order="C")
    out = cp.empty_like(xd)
    tab = cp.full((n, k + 2, k + 2), cp.nan)
    fn((n,), (128,), (np.int32(n), np.int32(eq), xd, gd, hd, tab, out))
    got = out.get()
    np.testing.assert_array_equal(xd.get(), x)
    np.testing.assert_array_equal(gd.get(), g)
    np.testing.assert_array_equal(hd.get(), h[:, *np.triu_indices(k)])
    return got


### Check CPU quadratic subproblem solvers across bounds and curvature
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
                    cpuSqp(lks, p, q, out, h, grad, q_side, gl=True)
                    self.assertLess(np.linalg.eigvalsh(h[0])[-1], 0.0)
                    self.assertGreater(np.max(np.abs(grad)), 1e-7)
                    np.testing.assert_allclose(out, x, atol=2e-14, rtol=0.0)


### Check native CUDA row solvers and shared-memory tableaux
class CudaSolverTest(unittest.TestCase):
    def test_shared_tableaux_preserve_global_solutions_at_storage_boundaries(self):
        rng = np.random.default_rng(632)
        tiled = gpu._TILED_CUDA_SOURCE.replace("#if FM_K <= 74\n", "#if 0\n")
        with cudaSession() as cp:
            for k in (8, 12, 16, 23, 24, 56, 64, 74, 75, 96, 97, 128):
                for gl in (False, True):
                    src = gpu._CUDA_SOURCE + (gpu._LIKELIHOOD_CUDA_SOURCE if gl else "") + tiled
                    mod = cp.RawModule(
                        code=gpu._kernelSource(src, k, 128, gl), options=("--std=c++17",)
                    )
                    ref = mod.get_function("tile_solve")
                    names = ("tile_solve", "tile_weights", "tile_outer")
                    kern, _ = gpu._compileKernels(cp, k, 128, names, gl=gl, opt=gl)
                    D = {"cp": cp, "np": np, "M": 17, "N": 17, "K": k, "gl": gl}
                    W = D["tiled"] = gpu._tiledWorkspace(D, kern, mixed=False, rows=17)
                    for eq in (False, True):
                        x = rng.dirichlet(np.ones(k), 17) if eq else rng.uniform(0.0, 1.0, (17, k))
                        a = rng.normal(size=(17, k, k))
                        h = a @ a.transpose(0, 2, 1) + np.eye(k)
                        g = rng.normal(size=x.shape) * 10.0
                        h[0], h[1], h[2], h[3] = 0.0, -np.eye(k), 1.0, np.eye(k)
                        g[0], g[3] = 0.0, np.where(np.arange(k) % 2, -1.0, 1.0)
                        h[4:7] *= 1e-15
                        g[4:7] *= 1e-15
                        h[7:10] *= 1e15
                        g[7:10] *= 1e15
                        expected = cudaSolve(cp, ref, x, h, g, eq)
                        xd, gd = cp.asarray(x), cp.asarray(g)
                        hd = cp.asarray(h[:, *np.triu_indices(k)], order="C")
                        out = cp.empty_like(xd)
                        with self.subTest(K=k, gl=gl, eq=eq, shared=W.get("shared", 0)):
                            gpu._tiledSolve(D, xd, out, eq, gd, hd)
                            np.testing.assert_allclose(out.get(), expected, atol=2e-12, rtol=2e-12)
                            np.testing.assert_array_equal(xd.get(), x)
                            np.testing.assert_array_equal(gd.get(), g)
                            np.testing.assert_array_equal(hd.get(), h[:, *np.triu_indices(k)])

    def test_coupled_quadratics_match_independent_interior_and_bound_optima(self):
        rng = np.random.default_rng(627)
        with cudaSession() as cp:
            for k in (8, 16, 31, 32, 33, 64, 96, 127, 128):
                for gl in (False, True):
                    kern, _ = gpu._compileKernels(cp, k, 128, ["tile_solve"], gl=gl, opt=gl)
                    for eq in (False, True):
                        xs, hs, gs, expected = [], [], [], []
                        for scale in (1e-15, 1.0, 1e15):
                            for mode in ("interior", "lower", "upper"):
                                x = rng.dirichlet(np.ones(k)) if eq else rng.uniform(0.1, 0.9, k)
                                if eq and gl:
                                    x = (1.0 - k * 1e-5) * x + 1e-5
                                z = (
                                    rng.dirichlet(np.full(k, 2.0))
                                    if eq
                                    else rng.uniform(0.2, 0.8, k)
                                )
                                mu = np.zeros(k)
                                if mode == "lower":
                                    z[::3], mu[::3] = 0.0, 0.2 * scale
                                elif mode == "upper":
                                    if eq:
                                        z[:], mu[:] = 0.0, 0.1 * scale
                                        z[k // 2], mu[k // 2] = 1.0, -0.2 * scale
                                    else:
                                        z[::3], mu[::3] = 1.0, -0.2 * scale
                                if eq:
                                    z /= z.sum()
                                a = rng.normal(size=(k, 7)) / np.sqrt(k)
                                h = scale * (a @ a.T + np.diag(rng.uniform(1.0, 2.0, k)))
                                g = h @ (z - x) + (0.23 * scale if eq else 0.0) - mu
                                xs.append(x)
                                hs.append(h)
                                gs.append(g)
                                expected.append(constrain(x, z, eq, gl))
                        x, h, g = np.array(xs), np.array(hs), np.array(gs)
                        with self.subTest(K=k, gl=gl, eq=eq):
                            got = cudaSolve(cp, kern["tile_solve"], x, h, g, eq)
                            np.testing.assert_allclose(got, expected, atol=2e-10, rtol=2e-10)
                            self.assertTrue(np.isfinite(got).all())
                            self.assertGreaterEqual(got.min(), 0.0)
                            self.assertLessEqual(got.max(), 1.0)
                            if eq:
                                np.testing.assert_allclose(got.sum(axis=1), 1.0, atol=2e-12, rtol=0)
                            if gl:
                                self.assertLessEqual(np.max(np.abs(got - x)), 0.02 + 2e-12)

    def test_tiled_solver_preserves_called_and_likelihood_maps(self):
        rng = np.random.default_rng(629)
        with cudaSession() as cp:
            for k in (24, 32, 48, 56, 64, 128):
                p = rng.uniform(0.1, 0.9, (151, k))
                q = rng.dirichlet(np.ones(k), 157)
                x = rng.binomial(2, p @ q.T).astype(np.uint8)
                x[::13, ::11] = 9
                for gl in (False, True):
                    if gl:
                        g = kernels.likelihoodData(calledToLikelihood(x, 0.01))
                        d = gpu._likelihoodResidentBackend(cp, np, g, p, q, mixed=True)
                    else:
                        d = gpu._residentBackend(cp, np, packGenotypes(x), p, q, mixed=True)
                    w, pp, qq = d["tiled"], d["P"], d["Q"]
                    po, qo = cp.empty_like(pp), cp.empty_like(qq)
                    ref = cudaReference(cp, k, gl)
                    for mixed in (False, True):
                        gpu._tiledQMap(d, pp, qq, qo, mixed)
                        expected_q = qo.get()
                        gpu._tiledPMap(d, pp, qo, po, mixed)
                        expected_p = po.get()
                        q_in = qo.copy()
                        tab = cp.empty((w["n"], k + 2, k + 2))
                        with (
                            self.subTest(K=k, gl=gl, mixed=mixed),
                            patch.dict(w, solve=ref, tab=tab, shared=0),
                        ):
                            gpu._tiledQMap(d, pp, qq, qo, mixed)
                            gpu._tiledPMap(d, pp, q_in, po, mixed)
                            np.testing.assert_allclose(po.get(), expected_p, atol=2e-12, rtol=2e-12)
                            np.testing.assert_allclose(qo.get(), expected_q, atol=2e-12, rtol=2e-12)

    def test_blas_solvers_share_frequency_scratch_and_preserve_native_maps(self):
        rng = np.random.default_rng(631)
        with cudaSession() as cp:
            for k in (8, 12, 16):
                for m, n in ((101, 103), (151, 157), (1025, 1031)):
                    p = rng.uniform(0.1, 0.9, (m, k))
                    q = rng.dirichlet(np.ones(k), n)
                    x = rng.integers(0, 3, (m, n), dtype=np.uint8)
                    x[::13, ::11] = 9
                    for gl in (False, True):
                        if gl:
                            lk = rng.random((m, n, 3), dtype=np.float32)
                            lk /= lk.sum(axis=2, keepdims=True)
                            lk[x == 9] = np.float32(1 / 3)
                            g = kernels.likelihoodData(lk)
                            d = gpu._likelihoodResidentBackend(cp, np, g, p, q, mixed=True)
                        else:
                            d = gpu._residentBackend(cp, np, packGenotypes(x), p, q, mixed=True)
                        w, pp, qq = d["blas"], d["P"], d["Q"]
                        po, qo = cp.empty_like(pp), cp.empty_like(qq)
                        calls = []
                        solve = w["solve"]

                        def record(grid, block, args):
                            tab = args[5]
                            self.assertEqual(tab.dtype, cp.float64)
                            self.assertEqual(tab.shape, (1,))
                            calls.append(grid[0])
                            solve(grid, block, args)

                        with self.subTest(K=k, M=m, gl=gl):
                            with patch.dict(w, solve=record):
                                gpu._residentMap(d, pp, qq, po, qo, True)
                            expected = po.get(), qo.get()
                            count = sum(
                                1
                                for owner, step in ((n, w["n"]), (m, w["m"]))
                                for _ in range(0, owner, step)
                            )
                            self.assertEqual(len(calls), count)
                            with patch.dict(w, solve=None):
                                gpu._residentMap(d, pp, qq, po, qo, True)
                            np.testing.assert_allclose(
                                po.get(), expected[0], atol=2e-12, rtol=2e-12
                            )
                            np.testing.assert_allclose(
                                qo.get(), expected[1], atol=2e-12, rtol=2e-12
                            )
                            np.testing.assert_array_equal(pp.get(), p)
                            np.testing.assert_array_equal(qq.get(), q)

    def test_parallel_bound_scan_preserves_ties_and_zero_steps(self):
        rng = np.random.default_rng(630)
        src = (
            gpu._CUDA_SOURCE
            + gpu._TILED_CUDA_SOURCE
            + r"""
extern "C" __global__ void check_step(
        int n, double *tab, const double *x, const unsigned char *swept,
        double *dlt, double *steps, int *hits) {
    const int row = blockIdx.x;
    __shared__ double tmp[FM_Q_SIZE], a[FM_Q_SIZE], step;
    __shared__ int piv, good;
    if (threadIdx.x == 0) good = 1;
    __syncthreads();
    tile_step(tab + row * n * n, n, x + row * FM_K, swept + row * FM_K,
        dlt + row * FM_K, tmp, a, step, piv, good);
    if (threadIdx.x == 0) steps[row] = step, hits[row] = piv;
}
"""
        )
        with cudaSession() as cp:
            for k in (3, 7, 8, 16, 17, 31, 32, 33, 64, 65, 127, 128):
                mod = cp.RawModule(
                    code=gpu._kernelSource(src, k, 128, False), options=("--std=c++17",)
                )
                fn = mod.get_function("check_step")
                x = rng.uniform(0.1, 0.9, (9, k))
                d = rng.uniform(-0.2, 0.2, x.shape)
                g = rng.normal(size=x.shape)
                active = (rng.random(x.shape) < 0.7).astype(np.uint8)
                x[:3], d[:3], active[:3] = 0.5, 0.0, 1
                g[0], g[1], g[2] = 1.0, -1.0, 0.5
                active[3], g[4] = 0, 0.0
                x[5:8], d[5:8], active[5:8] = 0.5, 0.0, 1
                g[5], g[6], g[7] = 0.25, -0.25, 1e-11
                d[5, [0, k // 2, k - 1]] = 0.75
                d[6, [1, k // 2, k - 2]] = -0.75
                x[8] = np.arange(k) % 2
                g[8], d[8], active[8] = np.where(x[8] == 0, -1.0, 1.0), 0.0, 1
                steps, hits = np.ones(9), np.full(9, -1, dtype=np.int32)
                for row in range(9):
                    for i in range(k):
                        v = g[row, i]
                        lim = 1.0 - x[row, i] - d[row, i] if v > 0.0 else -x[row, i] - d[row, i]
                        if active[row, i] and abs(v) > 1e-10 and lim / v < steps[row]:
                            steps[row], hits[row] = max(lim / v, 0.0), i
                expected = d + np.where(active, steps[:, None] * g, 0.0)
                rhs = np.where(active, (1.0 - steps[:, None]) * g, g)
                for eq in (False, True):
                    n = k + int(eq) + 1
                    tab = np.zeros((9, n, n))
                    tab[:, :k, -1] = tab[:, -1, :k] = g
                    td, xd, ad, dd = (
                        cp.asarray(tab),
                        cp.asarray(x),
                        cp.asarray(active),
                        cp.asarray(d),
                    )
                    st, it = cp.empty(9), cp.empty(9, dtype=cp.int32)
                    for block in (32, 64, 128, 256):
                        if block < k:
                            continue
                        td.set(tab)
                        dd.set(d)
                        fn((9,), (block,), (np.int32(n), td, xd, ad, dd, st, it))
                        with self.subTest(K=k, eq=eq, block=block):
                            np.testing.assert_array_equal(st.get(), steps)
                            np.testing.assert_array_equal(it.get(), hits)
                            np.testing.assert_allclose(dd.get(), expected, atol=2e-15, rtol=2e-15)
                            np.testing.assert_allclose(
                                td.get()[:, :k, -1], rhs, atol=2e-15, rtol=2e-15
                            )
                            np.testing.assert_array_equal(td.get()[:, :k, -1], td.get()[:, -1, :k])
                            np.testing.assert_array_equal(xd.get(), x)
                            np.testing.assert_array_equal(ad.get(), active)

    def test_tiled_solver_preserves_difficult_curvature_and_empty_rows(self):
        rng = np.random.default_rng(628)
        with cudaSession() as cp:
            for k in (32, 64, 128):
                for gl in (False, True):
                    ref = cudaReference(cp, k, gl)
                    kern, _ = gpu._compileKernels(cp, k, 128, ["tile_solve"], gl=gl, opt=gl)
                    for eq in (False, True):
                        xs, hs, gs = [], [], []
                        for case in range(6):
                            x = rng.dirichlet(np.ones(k)) if eq else rng.uniform(0.05, 0.95, k)
                            h, g = np.eye(k), rng.normal(size=k)
                            if case == 0:
                                h[:], g[:] = 0.0, 0.0
                            elif case == 1:
                                h = np.diag(np.geomspace(1.0, 1e-15, k))
                            elif case == 2:
                                h[-2, -1] = h[-1, -2] = 2.0
                            elif case == 3:
                                h = -h
                            elif case == 4:
                                h[:] = 1.0
                            else:
                                h[:], h[0, 0] = 0.0, 1.0
                            xs.append(x)
                            hs.append(h)
                            gs.append(g)
                        x, h, g = np.array(xs), np.array(hs), np.array(gs)
                        with self.subTest(K=k, gl=gl, eq=eq):
                            expected = cudaSolve(cp, ref, x, h, g, eq)
                            got = cudaSolve(cp, kern["tile_solve"], x, h, g, eq)
                            np.testing.assert_allclose(got, expected, atol=2e-12, rtol=2e-12)

    def test_tiled_pdqp_matches_tableau_across_active_sets_and_fallbacks(self):
        rng = np.random.default_rng(633)
        tiled = gpu._TILED_CUDA_SOURCE.replace("#if FM_K >= 16\n", "#if 0\n")
        with cudaSession() as cp:
            for k in (16, 24, 64, 128):
                for gl in (False, True):
                    src = gpu._CUDA_SOURCE + (gpu._LIKELIHOOD_CUDA_SOURCE if gl else "") + tiled
                    mod = cp.RawModule(
                        code=gpu._kernelSource(src, k, 128, gl), options=("--std=c++17",)
                    )
                    tab_fn = mod.get_function("tile_solve")
                    names = ("tile_solve", "tile_weights", "tile_outer")
                    kern, _ = gpu._compileKernels(cp, k, 128, names, gl=gl, opt=gl)
                    D = {"cp": cp, "np": np, "M": 12, "N": 12, "K": k, "gl": gl}
                    D["tiled"] = gpu._tiledWorkspace(D, kern, mixed=False, rows=12)
                    for eq in (False, True):
                        x = rng.dirichlet(np.ones(k), 12) if eq else rng.uniform(0.1, 0.9, (12, k))
                        a = rng.normal(size=(12, k, k)) / np.sqrt(k)
                        h = a @ a.transpose(0, 2, 1) + np.eye(k)
                        g = rng.normal(size=x.shape) * 4.0
                        g[0] *= 0.05
                        h[8], g[8] = 0.0, 0.0
                        h[9] = -np.eye(k)
                        h[10] = 1.0
                        h[11], h[11, -2, -1], h[11, -1, -2] = np.eye(k), 2.0, 2.0
                        expected = cudaSolve(cp, tab_fn, x, h, g, eq)
                        xd, gd = cp.asarray(x), cp.asarray(g)
                        hd = cp.asarray(h[:, *np.triu_indices(k)], order="C")
                        out = cp.empty_like(xd)
                        with self.subTest(K=k, gl=gl, eq=eq):
                            gpu._tiledSolve(D, xd, out, eq, gd, hd)
                            np.testing.assert_allclose(out.get(), expected, atol=2e-12, rtol=2e-12)
            for k in (74, 96):
                kern, _ = gpu._compileKernels(cp, k, 128, ("tile_solve",), gl=True, opt=True)
                self.assertGreaterEqual(kern["tile_solve"].max_threads_per_block, 256)


if __name__ == "__main__":
    unittest.main()
