"""Check bounded mixed-precision streaming for both input formats."""

__author__ = "Jonas Meisner"

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from helpers import _unpack, assertValid, loadCupy, makeEmFixture

from fastmixture2 import defaults, gpu, kernels, shared


### Check allocation bounds and low-memory fallback without CUDA
class StreamedPlanTest(unittest.TestCase):
    def test_rectangular_tiles_preserve_workspace_caps(self):
        def empty(shape, dtype):
            return SimpleNamespace(
                shape=shape, nbytes=int(np.prod(shape)) * np.dtype(dtype).itemsize
            )

        cp = SimpleNamespace(
            empty=empty,
            float32=np.float32,
            float64=np.float64,
            cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (64 << 30, 64 << 30))),
        )
        names = (
            "tile_solve",
            "tile_weights",
            "tile_weights32",
            "likelihood_weights32",
            "tile_outer",
            "tile_outer32",
            "tile_cast_outer32",
        )
        for gl in (False, True):
            for K in (5, 16, 32, 128):
                for N in (317, 500_000):
                    D = {
                        "cp": cp,
                        "M": 1_000_000,
                        "N": N,
                        "K": K,
                        "gl": gl,
                        "mode": "streamed",
                        "fixed": False,
                    }
                    W = gpu._tiledWorkspace(D, dict.fromkeys(names), mixed=True)
                    size = sum(
                        v.nbytes
                        for k, v in W.items()
                        if k not in ("g", "h") and hasattr(v, "nbytes")
                    )
                    self.assertLessEqual(size, defaults.GPU_SQP_WORKSPACE_BYTES)
                    self.assertLessEqual(W["g"].nbytes + W["h"].nbytes, defaults.GPU_SQP_STAT_BYTES)
                    self.assertEqual(W["s"].shape, W["m"] * min(N, W["n"]))
                    if K <= 16 and N == 317:
                        self.assertEqual(W["m"], 8192)

    def test_mixed_tiles_reuse_native_float64_statistics(self):
        cp = SimpleNamespace(
            empty=np.empty,
            float32=np.float32,
            float64=np.float64,
            cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (16 << 30, 16 << 30))),
        )
        names = (
            "tile_solve",
            "tile_weights",
            "tile_weights32",
            "tile_outer",
            "tile_outer32",
            "tile_cast_outer32",
        )
        for K in (4, 5, 10, 16):
            g, h = np.empty((137, K)), np.empty((137, K * (K + 1) // 2))
            D = {
                "cp": cp,
                "M": 139,
                "N": 137,
                "K": K,
                "mode": "streamed",
                "fixed": False,
                "g_q": g,
                "H_q": h,
            }
            kern = dict.fromkeys(names)
            full = gpu._tiledWorkspace(D, kern, mixed=True, rows=17)
            for key in ("tile_weights", "tile_outer"):
                kern.pop(key)
            W = gpu._tiledWorkspace(D, kern, mixed=True, rows=17, fp64=False)
            self.assertIs(W["g"], g)
            self.assertIs(W["h"], h)
            self.assertEqual(W["qn"], 137)
            self.assertEqual(W["q32"].shape, (17, K))
            self.assertEqual(W["p32"].shape, (17, K))
            self.assertEqual((W["m"], W["n"]), (full["m"], full["n"]))
            self.assertEqual(W["tab"].dtype, np.float64)
            self.assertEqual(W["g"].dtype, np.float64)
            self.assertEqual(W["h"].dtype, np.float64)
            self.assertEqual(set(full) - set(W), {"s", "w", "z", "t", "weights", "outer"})
            size = [
                sum(v.nbytes for k, v in w.items() if k not in ("g", "h") and hasattr(v, "nbytes"))
                for w in (full, W)
            ]
            self.assertLess(size[1], size[0])
            self.assertEqual(size[0] - size[1], 16 * (17 * 17 + 17 * K * (K + 1) // 2))

    def test_mixed_high_k_workspaces_remain_bounded(self):
        def empty(shape, dtype):
            return SimpleNamespace(
                shape=shape,
                nbytes=int(np.prod(shape)) * np.dtype(dtype).itemsize,
                dtype=np.dtype(dtype),
            )

        cp = SimpleNamespace(
            empty=empty,
            float32=np.float32,
            float64=np.float64,
            cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (64 << 30, 64 << 30))),
        )
        names = (
            "tile_solve",
            "tile_weights",
            "tile_weights32",
            "tile_outer",
            "tile_outer32",
            "tile_cast_outer32",
        )
        for K in (17, 32, 64, 128):
            shapes = []
            for N in (500_000, 1_000_000):
                D = {"cp": cp, "M": 1_000_000, "N": N, "K": K, "mode": "streamed", "fixed": False}
                W = gpu._tiledWorkspace(D, dict.fromkeys(names), mixed=True)
                stats = W["g"].nbytes + W["h"].nbytes
                scratch = sum(
                    v.nbytes for k, v in W.items() if k not in ("g", "h") and hasattr(v, "nbytes")
                )
                self.assertLessEqual(stats, defaults.GPU_SQP_STAT_BYTES)
                self.assertLessEqual(scratch, defaults.GPU_SQP_WORKSPACE_BYTES)
                self.assertEqual(W["h"].dtype, np.float64)
                self.assertLess(W["qn"], N)
                shapes.append((W["g"].shape, W["h"].shape))
            self.assertEqual(*shapes)

    def test_irreducible_mixed_oom_retries_float64(self):
        G, P, Q, _ = makeEmFixture("packed", 7, 5, 3)
        cp = SimpleNamespace(
            cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=MemoryError))
        )
        seen = []
        row = G["data"][0].nbytes

        def backend(*args, **kw):
            seen.append((kw["max_bytes"], kw["mixed"]))
            if kw["mixed"]:
                raise MemoryError
            return {"mixed": False}

        with (
            patch.object(defaults, "gpuTileBytes", return_value=row),
            patch.object(gpu, "_releaseCuda"),
            patch.object(gpu, "_prepareOptimizer", side_effect=lambda D, *_: D),
        ):
            D = gpu._streamedRetry(cp, np, backend, G, P, Q, {}, False, 0, mixed=True)
        self.assertEqual(seen, [(row, True), (row, False)])
        self.assertFalse(D["mixed"])


### Check actual native and cuBLAS kernels with shards and tile tails
class StreamedCudaTest(unittest.TestCase):
    def test_gl_statistics_preserve_bounds_masks_and_signed_curvature(self):
        cp = loadCupy()
        try:
            for K in (1, 2, 3, 4, 8, 16, 17, 32, 64, 128):
                M, N = (139, 137) if K >= 64 else (73, 53)
                G, P, Q, _ = makeEmFixture("likelihood", M, N, K)
                L = G["data"]
                L[0], L[1], L[2], L[3] = [0, 0, 1], [1, 0, 0], [0.49, 0.02, 0.49], 1 / 3
                L[4, 0] = [-0.0, 0.0, 1.0]
                P[0], P[1], P[2] = 1e-5, 1 - 1e-5, 0.5
                h = np.clip(P @ Q.T, 1e-5, 1 - 1e-5)
                l0, l1, l2 = L.astype(float).transpose(2, 0, 1)
                a = l0 - 2 * l1 + l2
                den = l0 * (1 - h) ** 2 + 2 * l1 * h * (1 - h) + l2 * h * h
                s = (2 * (l1 - l0) + 2 * a * h) / den
                w = s * s - 2 * a / den
                skip = np.signbit(l0) | ((l0 == l1) & (l1 == l2))
                s[skip], w[skip] = 0, 0
                self.assertTrue(np.any(w < 0))
                a, b = np.triu_indices(K)
                g, H = s.T @ P, w.T @ (P[:, a] * P[:, b])
                with (
                    self.subTest(K=K),
                    patch.object(gpu, "_tiledRows", return_value=17),
                    patch.object(defaults, "GPU_SQP_STAT_BYTES", 34 * 8 * (K + len(a))),
                ):
                    D = gpu._likelihoodStreamedBackend(
                        cp,
                        np,
                        G,
                        P,
                        Q,
                        max_bytes=11 * L[0].nbytes,
                        prefetch=False,
                        exact=True,
                        mixed=True,
                    )
                out = cp.empty_like(D["Q"])
                D["sqp_q"](D, D["P"], D["Q"], out, True)
                W = D.get("tiled")
                dg, dh = (W["g"], W["h"]) if W else (D["g_q"], D["H_q"])
                n = N if K <= 16 else N % W["qn"] or W["qn"]
                np.testing.assert_allclose(dg[:n].get(), g[-n:], atol=2e-4, rtol=5e-5)
                np.testing.assert_allclose(dh[:n].get(), H[-n:], atol=2e-4, rtol=5e-5)
                self.assertEqual(dg.dtype, cp.float64)
                self.assertEqual(dh.dtype, cp.float64)
                assertValid(P, out.get())
                del D, W, dg, dh, out
                gpu._releaseCuda(cp)
        finally:
            gpu._releaseCuda(cp)

    def test_shared_statistics_cover_marker_tiles_larger_than_samples(self):
        cp = loadCupy()
        try:
            for K, gl in ((K, gl) for K in (4, 16) for gl in (False, True)):
                G, P, Q, _ = makeEmFixture("likelihood" if gl else "packed", 139, 53, K)
                build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                D = build(
                    cp,
                    np,
                    G,
                    P,
                    Q,
                    max_bytes=G["data"].nbytes,
                    prefetch=False,
                    exact=True,
                    mixed=True,
                )
                W = D["tiled"]
                self.assertIs(W["g"], D["g_q"])
                self.assertIs(W["h"], D["H_q"])
                self.assertGreater(W["m"], Q.shape[0])
                self.assertGreaterEqual(W["g"].shape[0], W["m"])
                po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                for mixed in (True, False):
                    D["sqp" if gl else "map"](D, D["P"], D["Q"], po, qo, mixed)
                    assertValid(cp.asnumpy(po), cp.asnumpy(qo))
                del D, W, po, qo
                gpu._releaseCuda(cp)
        finally:
            gpu._releaseCuda(cp)

    def test_mixed_statistics_match_independent_float64_algebra(self):
        cp = loadCupy()
        try:
            for K in (1, 2, 3, 4, 8, 16, 17, 32, 64, 128):
                M, N = (139, 137) if K >= 64 else (73, 53)
                G, P, Q, _ = makeEmFixture("packed", M, N, K)
                G["data"].flags.writeable = False
                x = _unpack(G).astype(float)
                h = P @ Q.T
                s = x / h - (2 - x) / (1 - h)
                w = x / (h * h) + (2 - x) / ((1 - h) ** 2)
                s[x == 9] = w[x == 9] = 0
                a, b = np.triu_indices(K)
                g = s.T @ P
                H = w.T @ (P[:, a] * P[:, b])
                cap = 34 * 8 * (K + len(a))
                with (
                    self.subTest(K=K),
                    patch.object(gpu, "_tiledRows", return_value=17),
                    patch.object(defaults, "GPU_SQP_STAT_BYTES", cap),
                ):
                    D = gpu._streamedBackend(
                        cp,
                        np,
                        G,
                        P,
                        Q,
                        max_bytes=11 * G["data"][0].nbytes,
                        prefetch=False,
                        exact=True,
                        mixed=True,
                    )
                out = cp.empty_like(D["Q"])
                D["map_q"](D, D["P"], D["Q"], out, True)
                W = D.get("tiled")
                grad, hess = (W["g"], W["h"]) if W else (D["g_q"], D["H_q"])
                n = N if K <= 16 else N % W["qn"] or W["qn"]
                np.testing.assert_allclose(cp.asnumpy(grad[:n]), g[-n:], atol=2e-4, rtol=5e-5)
                np.testing.assert_allclose(cp.asnumpy(hess[:n]), H[-n:], atol=2e-4, rtol=5e-5)
                self.assertEqual(grad.dtype, cp.float64)
                self.assertEqual(hess.dtype, cp.float64)
                assertValid(P, cp.asnumpy(out))
                del D, out, grad, hess, W
                gpu._releaseCuda(cp)
        finally:
            gpu._releaseCuda(cp)

    def test_mixed_and_exact_maps_preserve_modes_with_async_tails(self):
        cp = loadCupy()
        try:
            for K, gl in ((K, gl) for K in (2, 5, 17, 128) for gl in (False, True)):
                M, N = (139, 137) if K == 128 else (73, 53)
                for fixed in (False, True):
                    G, P, Q, _ = makeEmFixture("likelihood" if gl else "packed", M, N, K)
                    G["mapped"] = True
                    G["data"].flags.writeable = False
                    before = G["data"].tobytes()
                    X = kernels.foldView(G, 1, 3, 429)
                    y = None if fixed else np.zeros(N, dtype=np.uint8)
                    if y is not None:
                        y[:2] = [1, min(K, 2)]

                        # Match the device's ordered row sum
                        expected = np.full((2, K), 1e-5)
                        expected[np.arange(2), y[:2] - 1] = 1.0 - 1e-5
                        expected /= np.cumsum(expected, axis=1)[:, -1:]
                    with (
                        self.subTest(K=K, gl=gl, fixed=fixed),
                        patch.object(gpu, "_tiledRows", return_value=17),
                        patch.object(
                            defaults, "GPU_SQP_STAT_BYTES", 34 * 8 * (K + K * (K + 1) // 2)
                        ),
                    ):
                        build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                        D = build(
                            cp,
                            np,
                            X,
                            P,
                            Q,
                            max_bytes=11 * G["data"][0].nbytes,
                            prefetch=True,
                            exact=True,
                            mixed=True,
                            fixed=fixed,
                        )
                    D.pop("G_cache", None)
                    D["cache_rows"] = 0
                    if not gl and gpu._useBlas(K):
                        W = D["tiled"]
                        self.assertFalse(any(key in W for key in ("s", "w", "z", "t")))
                        self.assertEqual(W["tab"].dtype, cp.float64)
                        self.assertIs(W["g"], D["g_q"])
                        self.assertIs(W["h"], D["H_q"])
                        del W
                    gpu._prepareSupervision(D, y)
                    p0 = D["P"].copy()
                    po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    fn = D["sqp_q" if fixed else "sqp"] if gl else D["map_q" if fixed else "map"]
                    for mixed in (True, False):
                        if fixed:
                            fn(D, D["P"], D["Q"], qo, mixed)
                            cp.copyto(po, D["P"])
                        else:
                            fn(D, D["P"], D["Q"], po, qo, mixed)
                        p, q = cp.asnumpy(po), cp.asnumpy(qo)
                        assertValid(p, q)
                        if y is not None:
                            np.testing.assert_allclose(q[:2], expected, atol=5e-15, rtol=0)
                        self.assertTrue(np.isfinite(D["likelihood"](D, po, qo)))
                        np.testing.assert_array_equal(cp.asnumpy(D["P"]), cp.asnumpy(p0))
                    self.assertEqual(G["data"].tobytes(), before)
                    self.assertTrue(D["async_tiles"])
                    del D, po, qo, p0
                    gpu._releaseCuda(cp)
        finally:
            gpu._releaseCuda(cp)

    def test_optimizer_finishes_with_exact_statistics(self):
        cp = loadCupy()
        try:
            for K in (2, 5, 17):
                G, P, Q, _ = makeEmFixture("packed", 139, 53, K)
                nrm = np.empty(53)
                shared.countPackedRows(G["data"], nrm, 53)
                flags = []
                proposal = gpu._sqpProposal

                def select(cp, np, G, P, Q, run, **kw):
                    D = gpu._streamedBackend(
                        cp,
                        np,
                        G,
                        P,
                        Q,
                        max_bytes=11 * G["data"][0].nbytes,
                        prefetch=False,
                        exact=True,
                        mixed=True,
                    )
                    return gpu._prepareOptimizer(D, None, False)

                def step(*args):
                    flags.append(args[10])
                    return proposal(*args)

                with (
                    self.subTest(K=K),
                    patch.object(gpu, "_selectBackend", side_effect=select),
                    patch.object(gpu, "_sqpProposal", side_effect=step),
                ):
                    res = gpu._sqpRun(
                        cp,
                        np,
                        G,
                        P,
                        Q,
                        nrm,
                        None,
                        {"iter": 4, "tole": 0.0, "check": 1, "quiet": True},
                        None,
                        False,
                    )
                self.assertTrue(flags[0])
                self.assertEqual(flags[-2:], [False, False])
                self.assertTrue(np.isfinite(res["like"]))
                assertValid(P, Q)
        finally:
            gpu._releaseCuda(cp)
