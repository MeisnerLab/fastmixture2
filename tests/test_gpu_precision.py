"""Check CUDA precision, EM reductions and bounded workspaces."""

__author__ = "Jonas Meisner"

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import assertValid, foldMask, loadCupy, makeLikelihoodFixture, packGenotypes

from fastmixture2 import defaults, functions, gpu, kernels

_WEIGHTS_SOURCE = r"""
// Recover probability terms through the production weights for pure calls.
extern "C" __global__ void precision_weights(
        const float *gl, const double *P, const double *Q,
        int count, double *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double *o = out + 4 * i;
    const float *x = gl + 3 * i;
    if (signbit(x[0])) {
        for (int j = 0; j < 4; ++j) o[j] = 0.0;
        return;
    }
    const double *p = P + (long long)i * FM_K;
    const double *q = Q + (long long)i * FM_K;
    const float alt[3] = {0, 0, 1}, ref[3] = {1, 0, 0};
    double a, b, h, u, tmp;
    gl_weights(x, p, q, a, b);
    gl_weights(alt, p, q, h, tmp);
    gl_weights(ref, p, q, tmp, u);
    o[0] = a;
    o[1] = b;
    o[2] = 2.0 / h;
    o[3] = 2.0 / u;
}
"""


### Compile a probe that exercises the production EM-weight helpers
def weightProbe(cp, K):
    src = gpu._LIKELIHOOD_CUDA_SOURCE + _WEIGHTS_SOURCE
    src = gpu._kernelSource(src, K, gpu._kernelConfiguration(K)[0], True)
    return cp.RawModule(code=src, options=("--std=c++17",)).get_function("precision_weights")


### Derive posterior allele weights with independent float64 arithmetic
def posterior(L, h, u, keep):
    x = L.astype(np.float64)
    w0, w1, w2 = x[..., 0] * u * u, 2.0 * x[..., 1] * h * u, x[..., 2] * h * h
    den = w0 + w1 + w2
    a = ((w1 + 2.0 * w2) / den) / h
    b = ((2.0 * w0 + w1) / den) / u
    flat = (x[..., 0] == x[..., 1]) & (x[..., 1] == x[..., 2])
    a[flat], b[flat] = 0.0, 0.0
    a[~keep], b[~keep] = 0.0, 0.0
    ll = np.log(den)
    ll[flat] = np.log(x[..., 0][flat])
    return a, b, float(ll[keep].sum())


### Derive simultaneous exact EM maps from independent posterior weights
def emReference(P, Q, a, b, y):
    sa, sb = a @ Q, b @ Q
    den = P * (sa - sb) + sb
    po = np.clip(np.divide(P * sa, den, out=P.copy(), where=den > 0.0), 1e-5, 1.0 - 1e-5)
    stat = (a - b).T @ P + b.sum(axis=0)[:, None]
    total = (Q * stat).sum(axis=1, keepdims=True)
    qo = np.clip(np.divide(Q * stat, total, out=Q.copy(), where=total > 0), 1e-5, 1.0 - 1e-5)
    qo /= qo.sum(axis=1, keepdims=True)
    qo[total[:, 0] <= 0.0] = Q[total[:, 0] <= 0.0]
    if y is not None:
        qo[y > 0] = Q[y > 0]
    return po, qo


class PrecisionCudaTest(unittest.TestCase):
    def test_gl_boundary_weights_and_maps_match_independent_posterior(self):
        cp = loadCupy()
        for K in (3, 8, 17):
            rng = np.random.default_rng(918)
            M, N = 43, 37
            P = rng.uniform(0.03, 0.97, (M, K))
            P[0], P[1] = 1e-5, 1.0 - 1e-5
            P[2] = np.where(np.arange(K) % 2, 1e-5, 1.0 - 1e-5)
            Q = rng.dirichlet(np.ones(K), N)
            Q[:K] = np.eye(K)
            L = rng.dirichlet([0.2, 0.3, 0.4], (M, N)).astype(np.float32)
            edge = np.float32(
                [
                    [1, 0, 0],
                    [0, 1, 0],
                    [0, 0, 1],
                    [0.6, 0.4, 1e-44],
                    [0.49, 0.02, 0.49],
                    [1 / 3] * 3,
                ]
            )
            L[0], L[1] = edge[np.arange(N) % 6], edge[(np.arange(N) + 4) % 6]
            L[3], L[:, -2] = np.float32(1 / 3), np.float32(1 / 3)
            L[4, ::2] = [1e-44, 1, -0.0]
            G, probe = kernels.likelihoodData(L), weightProbe(cp, K)
            for fold in (False, True):
                X = kernels.foldView(G, 1, 3, 918) if fold else G
                keep = ~foldMask((M, N), 1, 3, 918) if fold else np.ones((M, N), bool)
                for mode in ("joint", "fixed", "supervised"):
                    fixed, y, q = mode == "fixed", None, Q.copy()
                    if mode == "supervised":
                        y = np.zeros(N, np.uint8)
                        y[::11] = np.arange(y[::11].size) % K + 1
                        kernels.superQ(q, y)
                    h = np.clip(P @ q.T, 1e-5, 1.0 - 1e-5)
                    a, b, ll = posterior(L, h, 1.0 - h, keep)
                    pr, qr = emReference(P, q, a, b, y)
                    D = gpu._likelihoodResidentBackend(cp, np, X, P, q, fixed=fixed)
                    gpu._prepareSupervision(D, y)
                    pd, qd = cp.asarray(np.repeat(P, N, axis=0)), cp.asarray(np.tile(q, (M, 1)))
                    out = cp.empty((M * N, 4), cp.float64)
                    po = None if fixed else cp.empty_like(D["P"])
                    qo = cp.empty_like(D["Q"])
                    qy = D["Q"].copy()
                    gpu._superQ(D, qy)
                    qy = qy.get()
                    if y is not None:
                        np.testing.assert_allclose(qy[y > 0], q[y > 0], atol=1e-14, rtol=0)
                    with self.subTest(K=K, fold=fold, mode=mode):
                        probe(
                            ((M * N + 127) // 128,), (128,), (D["G"], pd, qd, np.int32(M * N), out)
                        )
                        got = out.get().reshape(M, N, 4)
                        hh, uu = got[..., 2].copy(), got[..., 3].copy()
                        hh[~keep], uu[~keep] = 0.5, 0.5
                        ar, br, _ = posterior(L, hh, uu, keep)
                        np.testing.assert_allclose(got[..., 0], ar, atol=2e-6, rtol=3e-11)
                        np.testing.assert_allclose(got[..., 1], br, atol=2e-6, rtol=3e-11)
                        np.testing.assert_array_equal(got[~keep], 0)
                        np.testing.assert_allclose(
                            hh[keep], h[keep], rtol=8 * (K + 2) * np.finfo(float).eps, atol=0
                        )
                        np.testing.assert_allclose(uu[keep], 1.0 - h[keep], rtol=3e-11, atol=2e-15)
                        if fixed:
                            D["map_q"](D, D["P"], D["Q"], qo)
                        else:
                            D["map"](D, D["P"], D["Q"], po, qo)
                        gpu._superQ(D, qo)
                        ap, aq = P if fixed else po.get(), qo.get()
                        np.testing.assert_allclose(aq, qr, atol=2e-12, rtol=5e-11)
                        if not fixed:
                            np.testing.assert_allclose(ap, pr, atol=2e-12, rtol=5e-11)
                        assertValid(ap, aq)
                        np.testing.assert_allclose(
                            D["likelihood"](D, D["P"], D["Q"]), ll, atol=1e-8, rtol=2e-13
                        )
                    del D, pd, qd, out, po, qo
        gpu._releaseCuda(cp)

    def test_cuda_collinear_called_maps_reach_exact_safeguards(self):
        cp = loadCupy()
        for K in (4, 8):
            with self.subTest(K=K):
                rng = np.random.default_rng(916)
                M, N = 257, 141
                p = rng.uniform(0.2, 0.8, (M, 1)) + 1e-5 * rng.normal(size=(M, K))
                q = rng.dirichlet(np.ones(K), N)
                geno = rng.binomial(2, p @ q.T).astype(np.uint8)
                geno[::13, ::11] = 9
                G = packGenotypes(geno)
                p0 = p.copy()
                nrm = 2.0 * np.count_nonzero(geno != 9, axis=0)
                start = kernels.loglikeMissing(G, p, q)
                attempts, checks, saves = [], [], []
                proposal, em = gpu._sqpProposal, gpu._cpuEmProposal

                # Fixed P isolates rounding of the near-collinear Q curvature
                def step(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed=False, tol=0.0):
                    self.assertIsNotNone(D["blas"])
                    result = proposal(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed, tol)
                    attempts.append((mixed, L, result[0]))
                    return result

                def confirm(*args, **kwargs):
                    checks.append(True)
                    return em(*args, **kwargs)

                def save(p, q, L, it):
                    exact = kernels.loglikeMissing(G, p, q)
                    tol = max(1e-8, 128.0 * np.finfo(float).eps * abs(exact))
                    self.assertLessEqual(abs(L - exact), tol)
                    assertValid(p, q)
                    np.testing.assert_array_equal(p, p0)
                    saves.append((exact, it))

                run = {"iter": 20, "tole": 1e-7, "check": 100, "quiet": True, "save": save}
                with (
                    patch.object(gpu, "_sqpProposal", side_effect=step),
                    patch.object(gpu, "_cpuEmProposal", side_effect=confirm),
                    patch.object(defaults, "CHECKPOINT_INTERVAL", 1),
                ):
                    result = gpu.sqpRun(G, p, q, nrm, None, run, L0=start, fixed=True)
                self.assertTrue(any(x[0] for x in attempts))
                self.assertTrue(any(not x[0] for x in attempts))
                retry = any(
                    a[0] and not b[0] and a[1] == b[1] for a, b in zip(attempts, attempts[1:])
                )
                self.assertTrue(
                    retry or checks, "No exact retry or EM convergence check was exercised"
                )
                tol = max(1e-8, 128.0 * np.finfo(float).eps * abs(start))
                self.assertTrue(all(b[0] >= a[0] - tol for a, b in zip(saves, saves[1:])))
                self.assertGreaterEqual(result["like"], start - tol)
                self.assertLessEqual(abs(result["like"] - saves[-1][0]), tol)
                self.assertLessEqual(result["iter"], run["iter"])
                self.assertNotEqual(result["status"], "numerical failure")
                np.testing.assert_array_equal(p, p0)
                assertValid(p, q)
        gpu._releaseCuda(cp)

    def test_cuda_mixed_tiled_statistics_accumulate_across_tails(self):
        cp = loadCupy()
        rng = np.random.default_rng(919)
        M, N, K = 779, 525, 17
        P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
        geno = rng.binomial(2, P @ Q.T).astype(np.uint8)
        geno[::13, ::11] = 9
        D = gpu._tiledBackend(cp, np, packGenotypes(geno), P, Q)
        W = D["tiled"]
        h = P @ Q.T
        s = geno / h - (2.0 - geno) / (1.0 - h)
        w = geno / (h * h) + (2.0 - geno) / ((1.0 - h) ** 2)
        s[geno == 9], w[geno == 9] = 0.0, 0.0
        i, j = np.triu_indices(K)
        gr, hr = s.T @ P, w.T @ (P[:, i] * P[:, j])
        solve = gpu._tiledSolve
        maps = []
        for rows, cols in ((W["m"], W["n"]), (89, 71)):
            W["m"], W["n"], W["qn"] = rows, cols, cols
            states = []

            def record(D, x, out, q_side, g, h):
                states.append((g.get(), h.get()))
                return solve(D, x, out, q_side, g, h)

            q = cp.empty_like(D["Q"])
            with (
                self.subTest(rows=rows, columns=cols),
                patch.object(gpu, "_tiledSolve", side_effect=record),
            ):
                D["map_q"](D, D["P"], D["Q"], q, True)
                gs, hs = (np.concatenate([x[a] for x in states]) for a in (0, 1))
                np.testing.assert_allclose(gs, gr, atol=3e-3, rtol=5e-5)
                np.testing.assert_allclose(hs, hr, atol=2e-3, rtol=5e-5)
                maps.append(q.get())
                assertValid(P, maps[-1])
        np.testing.assert_allclose(maps[0], maps[1], atol=3e-5, rtol=3e-4)
        del D, W, q
        gpu._releaseCuda(cp)

    def test_actual_first_map_survives_rejected_acceleration(self):
        cp = loadCupy()
        for k in (3, 17):
            _, g, p, q = makeLikelihoodFixture(M=67, N=43, K=k)
            g = kernels.foldView(g, 1, 3, 37)
            y = np.zeros(q.shape[0], np.uint8)
            y[::11] = 1
            kernels.superQ(q, y)
            for fixed in (False, True):
                for stream in (False, True):
                    for success in (False, True):
                        with self.subTest(k=k, fixed=fixed, stream=stream, success=success):
                            d = (
                                gpu._likelihoodStreamedBackend(
                                    cp,
                                    np,
                                    g,
                                    p,
                                    q,
                                    max_bytes=7 * q.shape[0] * 12,
                                    prefetch=False,
                                    exact=True,
                                    fixed=fixed,
                                )
                                if stream
                                else gpu._likelihoodResidentBackend(cp, np, g, p, q, fixed=fixed)
                            )
                            gpu._prepareOptimizer(d, y, fixed)
                            pr = None if fixed else cp.empty_like(d["P"])
                            qr = cp.empty_like(d["Q"])
                            fn = d["sqp_q" if fixed else "sqp"]
                            if fixed:
                                fn(d, d["P"], d["Q"], qr)
                            else:
                                fn(d, d["P"], d["Q"], pr, qr)
                            ref = d["likelihood"](d, d["P"] if fixed else pr, qr)
                            d["base"] = (
                                None if fixed else cp.full_like(d["P"], cp.nan),
                                cp.full_like(d["Q"], cp.nan),
                            )
                            d["sqp_q" if fixed else "sqp"] = MagicMock(wraps=fn)
                            correct = gpu._zalCorrect

                            def corrupt(*args, **kwargs):
                                correct(*args, **kwargs)
                                args[1].fill(cp.nan)

                            with (
                                patch.object(
                                    gpu,
                                    "_zalSolve",
                                    side_effect=lambda a, b: np.zeros_like(b) if success else None,
                                ),
                                patch.object(gpu, "_zalCorrect", side_effect=corrupt),
                                patch.object(gpu, "_zalScore", return_value=(ref - 11.0, False)),
                            ):
                                result = gpu._sqpProposal(
                                    cp,
                                    d,
                                    d["P"],
                                    d["Q"],
                                    d["p1"],
                                    d["p2"],
                                    d["q1"],
                                    d["q2"],
                                    d["Z"],
                                    ref - 10.0,
                                    False,
                                    fixed,
                                )
                            self.assertEqual(d["sqp_q" if fixed else "sqp"].call_count, 2)
                            self.assertTrue(result[1])
                            self.assertEqual(result[0], ref)
                            np.testing.assert_array_equal(d["q1"].get(), qr.get())
                            if not fixed:
                                np.testing.assert_array_equal(d["p1"].get(), pr.get())
                            if not success:
                                self.assertTrue(bool(cp.isnan(d["base"][1]).all().get()))
                            del d, pr, qr
                            gpu._releaseCuda(cp)


class PrecisionHostTest(unittest.TestCase):
    def test_optional_cache_is_bounded_reserve_safe_and_attempted_once(self):
        for fixed in (False, True):
            for which in ("enabled", "cap", "reserve", "oom"):
                with self.subTest(fixed=fixed, which=which):
                    p, q = np.full((7, 3), 0.4), np.full((5, 3), 1.0 / 3.0)
                    p1, p2 = (None, None) if fixed else (np.empty_like(p), np.empty_like(p))
                    q1, q2 = np.empty_like(q), np.empty_like(q)
                    size = q.nbytes + (0 if fixed else p.nbytes)
                    reserve = gpu.defaults.GPU_MEMORY_RESERVE_BYTES
                    free = reserve + size - 1 if which == "reserve" else reserve + size
                    cp = SimpleNamespace(
                        empty_like=MagicMock(
                            side_effect=MemoryError if which == "oom" else np.empty_like
                        ),
                        cuda=SimpleNamespace(
                            runtime=SimpleNamespace(memGetInfo=MagicMock(return_value=(free, 0))),
                            memory=SimpleNamespace(OutOfMemoryError=MemoryError),
                        ),
                    )
                    d = {
                        "gl": True,
                        "cp": cp,
                        "sqp": MagicMock(),
                        "sqp_q": MagicMock(),
                        "likelihood": MagicMock(),
                    }
                    z = {"up": [p[:0]]}
                    limit = size - 1 if which == "cap" else size
                    with (
                        patch.object(gpu.defaults, "SQP_BLAS_WORKSPACE_BYTES", limit),
                        patch.object(gpu, "_zalExtrapolate", return_value=False),
                        patch.object(gpu, "_zalScore", return_value=(11.0, True)),
                    ):
                        for _ in range(2):
                            self.assertEqual(
                                gpu._sqpProposal(
                                    cp, d, p, q, p1, p2, q1, q2, z, 10.0, False, fixed
                                ),
                                (11.0, True),
                            )
                    self.assertEqual(cp.cuda.runtime.memGetInfo.call_count, 1)
                    self.assertEqual(d["base"] is not None, which == "enabled")
                    want = (1 if fixed else 2) if which == "enabled" else int(which == "oom")
                    self.assertEqual(cp.empty_like.call_count, want)

    def test_backtracking_uses_only_explicit_current_saved_pair(self):
        for fixed in (False, True):
            for which in ("saved", "current", "none"):
                with self.subTest(fixed=fixed, which=which):
                    p, q = np.full((7, 3), 0.4), np.full((5, 3), 1.0 / 3.0)
                    a, b = (None if fixed else p + 0.01), q + 0.01
                    p1, p2 = (None, None) if fixed else (p + 0.02, np.empty_like(p))
                    q1, q2 = q + 0.02, np.empty_like(q)
                    cp = SimpleNamespace(copyto=MagicMock(side_effect=np.copyto))
                    d = {"cp": cp, "base": (None if fixed else p + 0.9, q + 0.9)}

                    def step(d, p, q, *out):
                        if fixed:
                            out[0].fill(0.2)
                        else:
                            out[0].fill(0.7)
                            out[1].fill(0.2)

                    d["sqp_q" if fixed else "sqp"] = MagicMock(side_effect=step)
                    d["likelihood"] = lambda *_args: 20.0
                    base = (a, b) if which == "saved" else (p1, q1) if which == "current" else None
                    result = gpu._likelihoodBacktrackProposal(
                        d, p, q, p1, p2, q1, q2, 10.0, fixed, 0.0, base=base
                    )
                    self.assertEqual(result, (20.0, True))
                    self.assertEqual(
                        d["sqp_q" if fixed else "sqp"].call_count, int(which == "none")
                    )
                    copies = (1 if fixed else 2) if which == "saved" else 0
                    self.assertEqual(cp.copyto.call_count, copies)
                    qr = (
                        b
                        if which == "saved"
                        else q + 0.02
                        if which == "current"
                        else np.full_like(q, 0.2)
                    )
                    np.testing.assert_array_equal(q1, qr)
                    if not fixed:
                        pr = (
                            a
                            if which == "saved"
                            else p + 0.02
                            if which == "current"
                            else np.full_like(p, 0.7)
                        )
                        np.testing.assert_array_equal(p1, pr)

    def test_resident_constructor_forwards_mixed_eligibility(self):
        p, q = np.ones((7, 17)), np.ones((5, 17))
        for mixed in (False, True):
            with patch.object(gpu, "_tiledBackend", return_value={}) as build:
                gpu._residentBackend(None, np, None, p, q, mixed=mixed)
            self.assertEqual(build.call_args.kwargs["mixed"], mixed)

    def test_exact_and_streamed_workspaces_omit_float32_storage(self):
        cp = SimpleNamespace(
            empty=np.empty,
            empty_like=np.empty_like,
            asarray=np.asarray,
            float32=np.float32,
            float64=np.float64,
            cuda=SimpleNamespace(
                runtime=SimpleNamespace(
                    deviceSynchronize=MagicMock(),
                    memGetInfo=MagicMock(return_value=(15 << 30, 16 << 30)),
                )
            ),
        )
        g = packGenotypes(np.zeros((311, 279), np.uint8))
        for k in (17, 128):
            p, q = np.full((311, k), 0.4), np.full((279, k), 1.0 / k)
            for mixed in (False, True):
                for stream in (False, True):
                    names = []

                    def compile(cp, k, block, kernels, **kwargs):
                        names.extend(kernels)
                        return dict.fromkeys(kernels), 0.0

                    with (
                        patch.object(gpu, "_compileKernels", side_effect=compile),
                        patch.object(gpu, "_prepareFold"),
                        patch.object(gpu, "_maskFoldTile"),
                    ):
                        d = gpu._tiledBackend(
                            cp,
                            np,
                            g,
                            p,
                            q,
                            mixed=mixed,
                            prefetch=False,
                            **({"max_bytes": 7 * g["data"][0].nbytes} if stream else {}),
                        )
                    enabled = mixed and not stream
                    w = d["tiled"]
                    self.assertEqual("p32" in w, enabled)
                    self.assertEqual("q32" in w, enabled)
                    self.assertEqual("tile_weights32" in names, enabled)
                    self.assertEqual("tile_outer32" in names, enabled)
                    size = sum(a.nbytes for a in w.values() if isinstance(a, np.ndarray))
                    limit = (
                        defaults.GPU_SQP_WORKSPACE_BYTES
                        if stream
                        else defaults.SQP_BLAS_WORKSPACE_BYTES
                    )
                    self.assertLessEqual(size, limit)
                    del d, w


### Build full-rank panels with interior and near-pure ancestry rows
def residentFixture(K, gl):
    rng = np.random.default_rng(967 + K)
    M, N = 257, 53
    p = rng.uniform(0.1, 0.9, (M, K))
    q = rng.dirichlet(np.ones(K), N)
    q[:K] = np.eye(K)
    np.clip(q, 1e-5, 1.0 - 1e-5, out=q)
    q /= q.sum(axis=1, keepdims=True)
    x = rng.binomial(2, p @ q.T).astype(np.uint8)
    x[::13, ::11] = 9
    if not gl:
        return packGenotypes(x), p, q
    L = np.full((M, N, 3), 0.01, np.float32)
    for i in range(3):
        L[..., i][x == i] = 0.98
    L[x == 9] = np.float32(1 / 3)
    L[::17, ::7] = [0.49, 0.02, 0.49]
    return kernels.likelihoodData(L), p, q


class ResidentPrecisionCudaTest(unittest.TestCase):
    def _checkMaps(self, gl):
        cp = loadCupy()
        for K in range(2, 17):
            G, p, q = residentFixture(K, gl)
            pr, qr = np.empty_like(p), np.empty_like(q)
            functions.sqpMap(G, p, q, pr, qr, functions.sqpState(p, q))
            self.assertGreater(np.max(np.abs(pr - p)), 1e-5)
            self.assertGreater(np.max(np.abs(qr - q)), 1e-5)
            if gl:
                D = gpu._likelihoodResidentBackend(cp, np, G, p, q, mixed=True)
            else:
                D = gpu._residentBackend(cp, np, G, p, q, mixed=True)
            self.assertEqual(D["blas"] is not None, K >= 4)
            po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
            fn, q_fn = (D["sqp"], D["sqp_q"]) if gl else (D["map"], D["map_q"])
            for mixed in (False, True):
                with self.subTest(K=K, gl=gl, mixed=mixed):
                    tol = 2e-4 if mixed else 2e-10
                    q_fn(D, D["P"], D["Q"], qo, mixed)
                    aq = qo.get()
                    np.testing.assert_allclose(aq, qr, atol=tol, rtol=tol)
                    fn(D, D["P"], D["Q"], po, qo, mixed)
                    ap, bq = po.get(), qo.get()
                    np.testing.assert_array_equal(bq, aq)
                    np.testing.assert_allclose(ap, pr, atol=tol, rtol=tol)
                    assertValid(ap, bq)
                    if gl:
                        self.assertGreaterEqual(bq.min(), 1e-5 - 1e-13)
                    np.testing.assert_array_equal(D["P"].get(), p)
                    np.testing.assert_array_equal(D["Q"].get(), q)
            del D, po, qo
        gpu._releaseCuda(cp)

    def test_called_resident_maps_match_cpu_blas(self):
        self._checkMaps(False)

    def test_likelihood_resident_maps_match_cpu_blas(self):
        self._checkMaps(True)


_BOOT_SOURCE = r"""
// Compare bootstrap and regular EM weights at the same probability.
extern "C" __global__ void boot_precision(
        const float *L, const double *h, double *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double p[FM_K], q[FM_K] = {};
    for (int k = 0; k < FM_K; ++k) p[k] = h[i];
    q[0] = 1.0;
    double a, b, c, d;
    boot_ratios(L, i, 0, 1, 0, h[i], a, b);
    gl_weights(L + 3 * i, p, q, c, d);
    out[4 * i] = a;
    out[4 * i + 1] = b;
    out[4 * i + 2] = c;
    out[4 * i + 3] = d;
}
"""


### Derive posterior weights without subtracting dosage from two
def bootWeights(L, h):
    x, u = L.astype(np.float64), 1.0 - h
    w0, w1, w2 = x[..., 0] * u * u, 2.0 * x[..., 1] * h * u, x[..., 2] * h * h
    den = w0 + w1 + w2
    a, b = (w1 + 2.0 * w2) / den / h, (2.0 * w0 + w1) / den / u
    flat = (x[..., 0] == x[..., 1]) & (x[..., 1] == x[..., 2])
    a[flat], b[flat] = 0.0, 0.0
    return a, b


### Check the actual shared helper and weighted bootstrap maps
class BootstrapPrecisionCudaTest(unittest.TestCase):
    def test_bootstrap_weights_share_the_stable_posterior_formula(self):
        cp = loadCupy()
        h = np.tile([1e-5, 0.3, 1.0 - 1e-5], 6)
        L = np.repeat(
            np.float32(
                [
                    [1, 0, 0],
                    [0, 1, 0],
                    [0, 0, 1],
                    [0.49, 0.02, 0.49],
                    [0.001, 0.099, 0.9],
                    [1 / 3] * 3,
                ]
            ),
            3,
            axis=0,
        )
        a, b = bootWeights(L, h)
        src = gpu._CUDA_SOURCE + gpu._LIKELIHOOD_CUDA_SOURCE
        src += gpu._TILED_CUDA_SOURCE + gpu._BOOT_CUDA_SOURCE + _BOOT_SOURCE
        src = gpu._kernelSource(src, 3, gpu._kernelConfiguration(3)[0], True)
        mod = cp.RawModule(code=src, options=("--std=c++17",))
        fn = mod.get_function("boot_precision")
        out = cp.empty((h.size, 4), cp.float64)
        fn((1,), (128,), (cp.asarray(L), cp.asarray(h), out, np.int32(h.size)))
        got = out.get()
        np.testing.assert_array_equal(got[:, :2], got[:, 2:])
        np.testing.assert_allclose(got[:, 0], a, atol=2e-13, rtol=2e-14)
        np.testing.assert_allclose(got[:, 1], b, atol=2e-13, rtol=2e-14)
        del mod, fn, out
        gpu._releaseCuda(cp)

    def test_weighted_boundary_maps_and_em_rescue_preserve_modes(self):
        cp = loadCupy()
        rng = np.random.default_rng(947)
        M, N = 37, 43
        u = np.array([0, 1, 2, 3, 6, 12, 18, 25, 36], np.uint32)
        w = np.array([2, 5, 0, 4, 5, 6, 3, 8, 3], np.uint32)
        for K in (3, 17):
            P = rng.uniform(0.1, 0.9, (M, K))
            P[0], P[1] = 1e-5, 1.0 - 1e-5
            Q = rng.dirichlet(np.ones(K), N)
            Q[:K] = np.eye(K)
            L = rng.dirichlet([0.3, 0.2, 0.4], (M, N)).astype(np.float32)
            L[0], L[1] = [0.49, 0.02, 0.49], [0.9, 0.099, 0.001]
            L[3], L[:, -1] = np.float32(1.0 / 3.0), np.float32(1.0 / 3.0)
            L[u[4], :3] = [0.333, 0.334, 0.333]
            G = kernels.likelihoodData(L)
            for mode in ("joint", "fixed", "supervised"):
                fixed, y, q = mode == "fixed", None, Q.copy()
                if mode == "supervised":
                    y = np.zeros(N, np.uint8)
                    y[-3:] = [1, 2, 3]
                q_start = q.copy()
                for streamed in (False, True):
                    with self.subTest(K=K, mode=mode, streamed=streamed):
                        run = {"fixed": fixed}
                        if streamed:
                            run["boot_bytes"] = 5 * G["data"][0].nbytes
                        D = gpu._bootBackend(cp, np, G, P, q, y, run)
                        D["u"] = u
                        if "s" in D:
                            D["s"][: u.size].set(u)
                        D["w"][: u.size].set(w)
                        p = D["P"][: u.size]
                        p.set(P[u])
                        cp.copyto(D["Q"], D["Q0"])
                        gpu._superQ(D, D["Q"])
                        q0 = D["Q"].get()
                        if y is not None:
                            np.testing.assert_array_equal(D["Q0"].get()[y > 0], q0[y > 0])
                        h = np.clip(P[u] @ q0.T, 1e-5, 1.0 - 1e-5)
                        a, b = bootWeights(L[u], h)
                        sa, sb = a @ q0, b @ q0
                        den = P[u] * sa + (1.0 - P[u]) * sb
                        pr = np.clip(
                            np.divide(P[u] * sa, den, out=P[u].copy(), where=den > 0),
                            1e-5,
                            1 - 1e-5,
                        )
                        pr[w == 0] = P[u[w == 0]]
                        t = (a - b).T @ (w[:, None] * P[u]) + (w[:, None] * b).sum(0)[:, None]
                        obs = np.any(L[u] != L[u, :, :1], axis=2)
                        n = 2.0 * (w[:, None] * obs).sum(axis=0)
                        keep = n > 0.0
                        qr = q0.copy()
                        qr[keep] = np.clip(q0[keep] * t[keep] / n[keep, None], 1e-5, 1.0 - 1e-5)
                        qr[keep] /= qr[keep].sum(axis=1, keepdims=True)
                        if y is not None:
                            qr[y > 0] = q0[y > 0]
                        po = None if fixed else D["P1"][: u.size]
                        gpu._bootScan(D, p, D["Q"], po, D["Q1"])
                        np.testing.assert_allclose(D["Q1"].get(), qr, atol=2e-10, rtol=2e-10)
                        if not fixed:
                            np.testing.assert_allclose(po.get(), pr, atol=2e-10, rtol=2e-10)
                        L0 = gpu._bootScan(D, p, D["Q"])
                        L1 = gpu._bootScan(D, p if fixed else po, D["Q1"])
                        p2 = None if fixed else D["P2"][: u.size]
                        gpu._bootScan(D, p if fixed else po, D["Q1"], p2, D["Q2"])
                        L2 = gpu._bootScan(D, p if fixed else p2, D["Q2"])
                        ll = gpu._bootEmStep(D, L0)
                        self.assertGreaterEqual(ll + 1e-9, max(L0, L1, L2))
                        self.assertAlmostEqual(ll, gpu._bootScan(D, p, D["Q"]), places=9)
                        assertValid(p.get(), D["Q"].get())
                        if fixed:
                            np.testing.assert_array_equal(p.get(), P[u])
                        if y is not None:
                            np.testing.assert_array_equal(D["Q"].get()[y > 0], q0[y > 0])
                        np.testing.assert_array_equal(q, q_start)
                        del D, p, po, p2
        gpu._releaseCuda(cp)


_EM_SOURCE = r"""
extern "C" __global__ void probe_boot_sum(
        const double *x, double *out, int count) {
    const int t = threadIdx.x;
    for (int i = 0; i < count; ++i) {
        const long long j = ((long long)blockIdx.x * count + i) * 128 + t;
        out[j] = boot_sum(x[j]);
    }
}

extern "C" __global__ void probe_gl_reduce(
        const double *x, double *out, int count) {
    extern __shared__ double shared[];
    double val[2 * FM_K];
    for (int k = 0; k < count; ++k)
        val[k] = x[((long long)blockIdx.x * count + k) * FM_BLOCK + threadIdx.x];
    gl_reduce(shared, val, count);
    if (threadIdx.x == 0)
        for (int k = 0; k < count; ++k) out[blockIdx.x * count + k] = shared[k * FM_BLOCK];
}
"""


### Compile the production helpers without unrelated kernels
def reductionProbe(cp, K, block):
    src = gpu._LIKELIHOOD_CUDA_SOURCE
    a = src.index("__device__ __forceinline__ void gl_reduce(")
    b = src.index('extern "C" __global__ void update_p_likelihood(', a)
    gl = src[a:b]
    src = gpu._BOOT_CUDA_SOURCE
    a, b = src.index("__device__ double boot_sum("), src.index("__device__ double boot_entry(")
    src = (
        "#define FM_K %(components)d\n#define FM_BLOCK %(block_size)d\n"
        + gl
        + src[a:b]
        + _EM_SOURCE
    )
    return cp.RawModule(code=gpu._kernelSource(src, K, block, True), options=("--std=c++17",))


### Reproduce the original binary tree with independent FP64 additions
def reductionTree(x):
    x = x.copy()
    n = x.shape[-1] // 2
    while n:
        x[..., :n] += x[..., n : 2 * n]
        n //= 2
    return x[..., 0]


### Include cancellation, scale changes, signed zeros and tiny values
def reductionValues(n):
    rng = np.random.default_rng(979)
    x = rng.standard_normal((12, n))
    x[0], x[1], x[2] = 0.0, -0.0, 1.0
    x[3] = np.where(np.arange(n) % 2, -1.0, 1.0)
    x[4] = np.resize([2.0**53, 1.0, -(2.0**53), 1.0], n)
    x[5] = np.resize([2.0**900, 2.0**-900, -(2.0**900), -(2.0**-900)], n)
    x[6] = np.where(np.arange(n) < n // 2, 2.0**54, -(2.0**54))
    x[7] = rng.integers(-16, 17, n) * 2.0**-40
    x[8] *= np.exp2(rng.integers(-900, 901, n))
    x[9] = np.nextafter(1.0, 2.0)
    x[10] = np.where(np.arange(n) % 8 == 0, np.finfo(float).tiny, 0.0)
    x[11] = np.resize([1e-300, -1e-300, 1e-310, -1e-310], n)
    return x


class EmReductionCudaTest(unittest.TestCase):
    def test_boot_sum_matches_binary_tree_for_every_thread_and_repeated_calls(self):
        cp = loadCupy()
        v = reductionValues(128)
        x = np.stack([np.roll(v, 3 * i, axis=1) for i in range(5)])
        ref = np.broadcast_to(reductionTree(x)[..., None], x.shape)
        out = cp.empty(x.shape, cp.float64)
        mod = reductionProbe(cp, 3, 128)
        mod.get_function("probe_boot_sum")((5,), (128,), (cp.asarray(x), out, np.int32(v.shape[0])))
        got = out.get()
        np.testing.assert_array_equal(got, ref)
        self.assertEqual(got.tobytes(), ref.tobytes())

    def test_gl_reduce_matches_binary_tree_at_each_supported_block_size(self):
        cp = loadCupy()
        for K in (1, 3, 8, 16):
            for block in (32, 64, 128):
                v, mod = reductionValues(block), reductionProbe(cp, K, block)
                fn = mod.get_function("probe_gl_reduce")
                for count in (K, 2 * K):
                    x = np.stack(
                        [
                            np.roll(v[(np.arange(count) + i) % len(v)], i, axis=1)
                            for i in range(len(v))
                        ]
                    )
                    ref, out = reductionTree(x), cp.empty((len(v), count), cp.float64)
                    with self.subTest(K=K, block=block, count=count):
                        fn(
                            (len(v),),
                            (block,),
                            (cp.asarray(x), out, np.int32(count)),
                            shared_mem=count * block * 8,
                        )
                        got = out.get()
                        np.testing.assert_array_equal(got, ref)
                        self.assertEqual(got.tobytes(), ref.tobytes())


if __name__ == "__main__":
    unittest.main()
