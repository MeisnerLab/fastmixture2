"""Regression tests for bounded high-K CUDA updates."""

__author__ = "Jonas Meisner"

import mmap
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
from helpers import assertValid, loadCupy, packGenotypes

from fastmixture2 import defaults, functions, gpu, kernels


### Build full-rank statistics with missing and ambiguous entries
def fixture(K, gl=False, M=151, N=157):
    rng = np.random.default_rng(72)
    P = rng.uniform(0.1, 0.9, (M, K))
    Q = rng.dirichlet(np.ones(K), N)
    g = rng.binomial(2, P @ Q.T).astype(np.uint8)
    g[::19, ::23] = 9
    G = packGenotypes(g)
    if gl:
        L = np.full((M, N, 3), 0.01, dtype=np.float32)
        for a in range(3):
            L[:, :, a][g == a] = 0.98
        L[g == 9] = 1.0 / 3.0
        L[3, 5] = np.array([1, 0.05, 1]) / 2.05
        G = kernels.likelihoodData(L)
    return G, P, Q


### Check high-K validation and bounded scratch without a CUDA device
class LargePlanTest(unittest.TestCase):
    def test_mapping_advice_is_optional_and_preserves_transfer_errors(self):
        data = np.arange(72, dtype=np.uint8).reshape(9, 8)
        with tempfile.TemporaryDirectory() as dr:
            pth = Path(dr) / "panel.npy"
            np.save(pth, data)
            for mode in ("r", "r+", "c"):
                src = np.load(pth, mmap_mode=mode)
                advice = Mock()
                with patch.object(src, "_mmap", SimpleNamespace(madvise=advice)):
                    X = np.asarray(src)
                    if mode != "r":
                        X.flags.writeable = False
                        gpu._mappedAdvice(X, np, "MADV_SEQUENTIAL")
                    else:
                        X = np.array(X, copy=True)
                        X.flags.writeable = False
                        gpu._mappedAdvice(X, np, "MADV_SEQUENTIAL")
                        with patch.object(mmap, "MADV_SEQUENTIAL", None, create=True):
                            gpu._mappedAdvice(np.asarray(src), np, "MADV_SEQUENTIAL")
                    advice.assert_not_called()

            src = np.load(pth, mmap_mode="r")
            D = {"np": np, "G_host": np.asarray(src), "B": object(), "chunk": 3}
            advice = Mock(side_effect=OSError("advice unavailable"))
            constants = SimpleNamespace(MADV_SEQUENTIAL=2, MADV_NORMAL=0)
            with (
                patch.object(src, "_mmap", SimpleNamespace(madvise=advice)),
                patch.object(gpu, "mmap", constants),
                patch.object(gpu, "_deviceTiles", side_effect=RuntimeError("transfer failed")),
                self.assertRaisesRegex(RuntimeError, "transfer failed"),
            ):
                next(gpu._backendTiles(D))
            self.assertEqual(advice.call_args_list, [call(2), call(0)])

    def test_workspace_is_bounded_independently_of_panel_dimensions(self):
        names = (
            "tile_weights",
            "tile_weights32",
            "likelihood_weights32",
            "tile_outer",
            "tile_outer32",
            "tile_cast_outer32",
            "tile_solve",
        )
        for K in (17, 32, 64, 96, 100, 128):
            for gl in (False, True):
                D = {"cp": np, "M": 1_000_000, "N": 500_000, "K": K, "gl": gl}
                W = gpu._tiledWorkspace(D, dict.fromkeys(names))
                with self.subTest(K=K, gl=gl):
                    size = sum(x.nbytes for x in W.values() if isinstance(x, np.ndarray))
                    self.assertLessEqual(size, defaults.SQP_BLAS_WORKSPACE_BYTES)
                    self.assertLessEqual(W["m"], 1024)
                    self.assertLessEqual(W["n"], 1024)
                    self.assertEqual(W["s32"].dtype, np.float32)
                    self.assertEqual(W["h"].dtype, np.float64)
                    self.assertEqual(gpu._kernelConfiguration(K), (128, 0, 1024))

    def test_streamed_q_span_is_bounded_without_allocating_panel_statistics(self):
        def empty(shape, dtype):
            return SimpleNamespace(
                shape=shape, nbytes=int(np.prod(shape)) * np.dtype(dtype).itemsize
            )

        cp = SimpleNamespace(
            empty=empty,
            float64=np.float64,
            float32=np.float32,
            cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (64 << 30, 64 << 30))),
        )
        names = ("tile_weights", "tile_outer", "tile_solve")
        cap = 128 << 20
        with patch.object(defaults, "GPU_SQP_STAT_BYTES", cap, create=True):
            for K in (32, 64, 128):
                for gl in (False, True):
                    shape = None
                    for N in (500_000, 1_000_000):
                        D = {
                            "cp": cp,
                            "M": 1_000_000,
                            "N": N,
                            "K": K,
                            "gl": gl,
                            "mode": "streamed",
                            "fixed": False,
                        }
                        W = gpu._tiledWorkspace(D, dict.fromkeys(names), mixed=False)
                        with self.subTest(K=K, gl=gl, N=N):
                            self.assertLessEqual(W["g"].nbytes + W["h"].nbytes, cap)
                            self.assertGreater(W["qn"], W["n"])
                            self.assertLess(W["qn"], N)
                            self.assertEqual(W["qn"] % W["n"], 0)
                            self.assertEqual(W["g"].shape, (W["qn"], K))
                            self.assertEqual(W["h"].shape, (W["qn"], K * (K + 1) // 2))
                            size = sum(
                                x.nbytes
                                for key, x in W.items()
                                if key not in ("g", "h") and hasattr(x, "nbytes")
                            )
                            self.assertLessEqual(size, defaults.GPU_SQP_WORKSPACE_BYTES)
                            self.assertNotIn("s32", W)
                            if shape is not None:
                                self.assertEqual(W["g"].shape, shape)
                            shape = W["g"].shape

    def test_streamed_q_span_reserves_optimizer_supervision_and_device_headroom(self):
        M, N, K, total = 1_000_000, 500_000, 128, 16 << 30
        names = ("tile_weights", "tile_outer", "tile_solve")
        cap = 128 << 20
        reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
        supervision = 9 * N
        kp = K * (K + 1) // 2
        with patch.object(defaults, "GPU_SQP_STAT_BYTES", cap, create=True):
            for gl in (False, True):
                r0 = gpu._tiledRows(M, N, K, not gl)
                r1 = gpu._tiledRows(M, N, K, not gl, defaults.GPU_SQP_WORKSPACE_BYTES)
                row = 8 * r0 * (K + kp)
                scratch = 8 * r0 * ((K + 2) ** 2 + 2 * kp) + 16 * r0 * r0
                qn = cap // (8 * (K + kp)) // r1 * r1
                cases = (
                    (scratch, r0, r0),
                    (scratch + 2 * row - 1, r0, r0),
                    (scratch + 4 * row, r0, 4 * r0),
                    (defaults.GPU_SQP_WORKSPACE_BYTES + cap, r1, qn),
                )
                self.assertGreater(r1, r0)
                for fixed in (False, True):
                    work = gpu._optimizerBytes(M, N, K, fixed)
                    for space, r, qn in cases:
                        free = [work + supervision + reserve + space]

                        def empty(shape, dtype):
                            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
                            free[0] -= size
                            return SimpleNamespace(shape=shape, nbytes=size)

                        cp = SimpleNamespace(
                            empty=empty,
                            float64=np.float64,
                            float32=np.float32,
                            cuda=SimpleNamespace(
                                runtime=SimpleNamespace(memGetInfo=lambda: (free[0], total))
                            ),
                        )
                        D = {
                            "cp": cp,
                            "M": M,
                            "N": N,
                            "K": K,
                            "gl": gl,
                            "mode": "streamed",
                            "fixed": fixed,
                            "supervision_bytes": supervision,
                        }
                        W = gpu._tiledWorkspace(D, dict.fromkeys(names), mixed=False)
                        with self.subTest(gl=gl, fixed=fixed, space=space):
                            self.assertEqual(W["n"], r)
                            self.assertEqual(W["qn"], qn)
                            self.assertEqual(W["g"].shape[0], qn)
                            self.assertEqual(W["h"].shape[0], qn)
                            self.assertGreaterEqual(
                                free[0], work + supervision + reserve - 8 * r * (K + kp)
                            )

    def test_resident_and_bootstrap_keep_native_statistics_tiles(self):
        def empty(shape, dtype):
            shape = (shape,) if isinstance(shape, int) else tuple(shape)
            return SimpleNamespace(
                shape=shape, nbytes=int(np.prod(shape)) * np.dtype(dtype).itemsize
            )

        cp = SimpleNamespace(empty=empty, float64=np.float64, float32=np.float32)
        names = ("tile_weights", "tile_outer", "tile_solve")
        for K in (64, 100, 128):
            for gl in (False, True):
                for mode in (None, "resident"):
                    D = {"cp": cp, "M": 1_000_000, "N": 500_000, "K": K, "gl": gl}
                    if mode is not None:
                        D["mode"] = mode
                    W = gpu._tiledWorkspace(D, dict.fromkeys(names), mixed=False)
                    with self.subTest(K=K, gl=gl, mode=mode):
                        expected = {64: 512, 100: 256 if gl else 128, 128: 128}[K]
                        self.assertEqual(W["n"], expected)
                        self.assertEqual(W["qn"], W["n"])
                        self.assertEqual(W["g"].shape[0], W["n"])
                        self.assertEqual(W["h"].shape[0], W["n"])
                        self.assertNotIn("s32", W)

    def test_streamed_exact_tiles_grow_only_with_both_workspace_caps_available(self):
        M, N, total = 1_000_000, 500_000, 16 << 30
        names = ("tile_weights", "tile_outer", "tile_solve")
        cap = defaults.GPU_SQP_WORKSPACE_BYTES + defaults.GPU_SQP_STAT_BYTES
        for K in (64, 100):
            kp = K * (K + 1) // 2
            native = {64: 512, 100: 128}[K]
            padded = {64: 512, 100: 256}[K]
            exact = {64: 1024, 100: 512}[K]
            for fixed in (False, True):
                reserve = gpu._optimizerBytes(M, N, K, fixed)
                reserve += 9 * N + max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
                for space, r in (
                    (defaults.SQP_BLAS_WORKSPACE_BYTES, native),
                    (cap - 1, padded),
                    (cap, exact),
                ):
                    free = [reserve + space]

                    def empty(shape, dtype):
                        shape = (shape,) if isinstance(shape, int) else tuple(shape)
                        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
                        free[0] -= size
                        return SimpleNamespace(shape=shape, nbytes=size)

                    cp = SimpleNamespace(
                        empty=empty,
                        float64=np.float64,
                        float32=np.float32,
                        cuda=SimpleNamespace(
                            runtime=SimpleNamespace(memGetInfo=lambda: (free[0], total))
                        ),
                    )
                    D = {
                        "cp": cp,
                        "M": M,
                        "N": N,
                        "K": K,
                        "mode": "streamed",
                        "fixed": fixed,
                        "supervision_bytes": 9 * N,
                    }
                    W = gpu._tiledWorkspace(D, dict.fromkeys(names), mixed=False)
                    with self.subTest(K=K, fixed=fixed, space=space):
                        self.assertEqual(W["m"], r)
                        self.assertEqual(W["n"], r)
                        self.assertFalse(any(key.endswith("32") for key in W))
                        scratch = sum(
                            x.nbytes
                            for key, x in W.items()
                            if key not in ("g", "h") and hasattr(x, "nbytes")
                        )
                        limit = min(
                            defaults.GPU_SQP_WORKSPACE_BYTES,
                            max(defaults.SQP_BLAS_WORKSPACE_BYTES, space),
                        )
                        self.assertLessEqual(scratch, limit)
                        size = min(defaults.GPU_SQP_STAT_BYTES, space - scratch)
                        qn = size // (8 * (K + kp)) // r * r
                        self.assertEqual(W["qn"], qn)
                        self.assertEqual(W["g"].shape, (qn, K))
                        self.assertEqual(W["h"].shape, (qn, kp))
                        self.assertLessEqual(
                            W["g"].nbytes + W["h"].nbytes, defaults.GPU_SQP_STAT_BYTES
                        )
                        self.assertGreaterEqual(free[0], reserve)

    def test_small_streamed_sample_count_preserves_marker_statistics_storage(self):
        cp = SimpleNamespace(
            empty=np.empty,
            float64=np.float64,
            float32=np.float32,
            cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (16 << 30, 16 << 30))),
        )
        D = {"cp": cp, "M": 151, "N": 7, "K": 128, "mode": "streamed", "fixed": False}
        names = ("tile_weights", "tile_outer", "tile_solve")
        W = gpu._tiledWorkspace(D, dict.fromkeys(names), mixed=False)
        self.assertEqual(W["qn"], D["N"])
        self.assertLess(W["qn"], W["n"])
        self.assertEqual(W["g"].shape[0], W["n"])
        self.assertEqual(W["h"].shape[0], W["n"])
        self.assertGreaterEqual(W["g"].shape[0], W["m"])

    def test_q_span_restores_math_mode_after_statistics_failure(self):
        blas = SimpleNamespace(
            getMathMode=lambda _handle: 7, setMathMode=Mock(), CUBLAS_DEFAULT_MATH=0
        )
        cp = SimpleNamespace(
            cuda=SimpleNamespace(cublas=blas, device=SimpleNamespace(get_cublas_handle=lambda: 3))
        )
        W = {"m": 2, "n": 2, "qn": 4, "g": np.empty((4, 2)), "h": np.empty((4, 3))}
        D = {"cp": cp, "M": 3, "N": 5, "mode": "streamed", "tiled": W}
        p, q = np.full((3, 2), 0.4), np.full((5, 2), 0.5)
        with (
            patch.object(gpu, "_backendTiles", return_value=[(0, 3, 3, object())]),
            patch.object(gpu, "_tiledStats", side_effect=RuntimeError("statistics failed")),
            self.assertRaisesRegex(RuntimeError, "statistics failed"),
        ):
            gpu._tiledQMap(D, p, q, np.empty_like(q))
        self.assertEqual(blas.setMathMode.call_args_list, [call(3, 0), call(3, 7)])

    def test_invalid_k_is_rejected_before_loading_cuda(self):
        for gl in (False, True):
            for K in (0, 129):
                G, P, Q = fixture(K, gl)
                fit = gpu.likelihoodRun if gl else gpu.sqpRun
                nrm = np.full(Q.shape[0], 2.0 * P.shape[0])
                with self.subTest(gl=gl, K=K), patch.object(gpu, "_loadCupy") as load:
                    for call in (
                        lambda: fit(G, P, Q, nrm, None, {}),
                        lambda: gpu.bootRun(G, P, Q, None, np.random.default_rng(7), {}),
                        lambda: gpu.initializeUnsupervised(G, K, np.random.default_rng(7)),
                    ):
                        with self.assertRaisesRegex(ValueError, "K=1..128"):
                            call()
                    load.assert_not_called()


### Check actual cuBLAS statistics and cooperative CUDA active sets
class LargeCudaTest(unittest.TestCase):
    def test_packed_scores_cover_component_tails_and_bounds(self):
        cp = loadCupy()
        rng = np.random.default_rng(901)
        for K in (17, 18, 31, 32, 33, 64, 127, 128):
            block = gpu._kernelConfiguration(K)[0]
            kern, _ = gpu._compileKernels(cp, K, block, ["packed_loglike"])
            for N in (35, 257):
                P = rng.uniform(0.1, 0.9, (7, K))
                P[0], P[1] = 1e-5, 1.0 - 1e-5
                Q = np.full((N, K), 1e-5)
                Q[np.arange(N), np.arange(N) % K] = 1.0 - (K - 1) * 1e-5
                Q /= Q.sum(axis=1, keepdims=True)
                g = rng.integers(0, 3, (7, N), dtype=np.uint8)
                g[2] = 9
                G = packGenotypes(g)
                out = cp.empty(7, dtype=cp.float64)
                kern["packed_loglike"](
                    (7,),
                    (block,),
                    (
                        cp.asarray(G["data"]),
                        np.int32(7),
                        np.int32(N),
                        np.int32(G["data"].shape[1]),
                        cp.asarray(P),
                        cp.asarray(Q),
                        out,
                    ),
                    shared_mem=block * 8,
                )
                with self.subTest(K=K, N=N):
                    self.assertEqual(float(out[2].get()), 0.0)
                    ref = kernels.loglikeMissing(G, P, Q)
                    self.assertLess(
                        abs(float(out.sum().get()) - ref), 1e-9 * np.count_nonzero(g != 9)
                    )
        gpu._releaseCuda(cp)

    def test_likelihood_scores_cover_component_tails_folds_and_bounds(self):
        cp = loadCupy()
        rng = np.random.default_rng(903)
        names = ["likelihood_loglike", "deviance_fold_likelihood"]
        for K in (3, 16, 17, 18, 31, 128):
            block = gpu._kernelConfiguration(K)[0]
            kern, _ = gpu._compileKernels(cp, K, block, names, gl=True, opt=True)
            for N in (35, 1031):
                L = rng.uniform(0.01, 1.0, (7, N, 3))
                L = (L / L.sum(axis=2, keepdims=True)).astype(np.float32)
                P = rng.uniform(0.1, 0.9, (7, K))
                P[1], P[2] = 1e-5, 1.0 - 1e-5
                Q = np.full((N, K), 1e-5)
                Q[np.arange(N), np.arange(N) % K] = 1.0 - (K - 1) * 1e-5
                Q /= Q.sum(axis=1, keepdims=True)
                L[1], L[2], L[3] = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), np.float32(1 / 3)

                # Raw scaled triplets exercise the tiny-term log guard.
                L[4] = np.float32(1e-36)
                L[5] = np.float32(1 / 3)
                L[5, :, 2] = np.nextafter(np.float32(1 / 3), np.float32(1.0))
                mask = np.zeros((7, N), dtype=bool)
                mask[:, ::7] = True
                mask[0], mask[6] = False, True
                tagged = L.copy()
                for a in (0, 1):
                    tagged[:, :, a][mask] = -tagged[:, :, a][mask]
                flat = (L[:, :, 0] == L[:, :, 1]) & (L[:, :, 1] == L[:, :, 2])
                held = mask & ~flat
                args = (cp.asarray(tagged), np.int32(7), np.int32(N), cp.asarray(P), cp.asarray(Q))
                out = cp.empty(7, dtype=cp.float64)
                dev = cp.empty((7, 2), dtype=cp.float64)
                kern[names[0]]((7,), (block,), (*args, out), shared_mem=block * 8)
                kern[names[1]]((7,), (block,), (*args, dev), shared_mem=block * 8)
                out, dev = out.get(), dev.get()

                # Unit triplets exclude entries from the independent CPU score.
                train, test = L.copy(), L.copy()
                train[mask], test[~held] = 1.0, 1.0
                with self.subTest(K=K, N=N):
                    self.assertTrue(np.isfinite(out).all() and np.isfinite(dev).all())
                    self.assertEqual(out[6], 0.0)
                    self.assertEqual(dev[3, 0], 0.0)
                    self.assertEqual(dev[4, 0], 0.0)
                    np.testing.assert_array_equal(dev[:, 1], held.sum(axis=1))
                    for j in range(7):
                        a = kernels.loglike(
                            kernels.likelihoodData(train[j : j + 1], check=False), P[j : j + 1], Q
                        )
                        b = -kernels.loglike(
                            kernels.likelihoodData(test[j : j + 1], check=False), P[j : j + 1], Q
                        )
                        self.assertLess(abs(out[j] - a), 1e-9 * max(1, int((~mask[j]).sum())))
                        self.assertLess(abs(dev[j, 0] - b), 1e-9 * max(1, int(held[j].sum())))
        gpu._releaseCuda(cp)

    def test_mapped_streams_restore_advice_after_scans_and_early_close(self):
        cp = loadCupy()
        seq, normal = getattr(mmap, "MADV_SEQUENTIAL", None), getattr(mmap, "MADV_NORMAL", None)
        if seq is None or normal is None:
            self.skipTest("Sequential mapping advice is unavailable")
        for gl in (False, True):
            for sliced in (False, True):
                G, P, Q = fixture(17, gl, 43, 37)
                with tempfile.TemporaryDirectory() as dr:
                    pth = Path(dr) / "panel.npy"
                    np.save(pth, G["data"])
                    src = np.load(pth, mmap_mode="r")
                    if not hasattr(src._mmap, "madvise"):
                        self.skipTest("Mapping advice is unavailable")
                    idx = slice(1, -1) if sliced else slice(None)
                    G["data"], G["mapped"] = np.asarray(src)[idx], True
                    P = P[idx].copy()
                    data = G["data"].copy()
                    self.assertFalse(isinstance(G["data"], np.memmap) or G["data"].flags.writeable)
                    S = functions.sqpState(P, Q)
                    pr, qr = np.empty_like(P), np.empty_like(Q)
                    functions.sqpMap(G, P, Q, pr, qr, S)
                    for prefetch, n in ((False, 2), (True, 2), (False, 16), (True, 16)):
                        events, mm = [], src._mmap

                        def advise(value):
                            events.append(value)
                            mm.madvise(value)

                        class Pool(ThreadPoolExecutor):
                            def __exit__(self, *args):
                                result = super().__exit__(*args)
                                events.append("closed")
                                return result

                        D = gpu._tiledBackend(
                            cp,
                            np,
                            G,
                            P,
                            Q,
                            gl=gl,
                            max_bytes=7 * data[0].nbytes,
                            exact=True,
                            prefetch=prefetch,
                        )
                        if prefetch:
                            self.assertTrue(D.get("async_tiles", False))
                            D["cache_rows"] = 0
                        expected = [seq] + (["closed"] if prefetch else []) + [normal]
                        advice = Mock(side_effect=advise)
                        with (
                            self.subTest(gl=gl, sliced=sliced, prefetch=prefetch, threads=n),
                            patch.object(src, "_mmap", SimpleNamespace(madvise=advice)),
                            patch("concurrent.futures.ThreadPoolExecutor", Pool),
                            patch.dict(gpu.os.environ, OMP_NUM_THREADS=str(n)),
                        ):
                            rows = [B.get() for _, _, _, B in gpu._backendTiles(D)]
                            np.testing.assert_array_equal(np.concatenate(rows), data)
                            self.assertEqual(events, expected)
                            events.clear()
                            tiles = gpu._backendTiles(D)
                            _, _, _, B = next(tiles)
                            np.testing.assert_array_equal(B.get(), data[:7])
                            self.assertEqual(events, [seq])
                            tiles.close()
                            self.assertEqual(events, expected)
                            events.clear()
                            p, q = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                            D["sqp" if gl else "map"](D, D["P"], D["Q"], p, q)
                            np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                            np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                            L = D["likelihood"](D, p, q)
                            ref = kernels.loglikeMissing(G, p.get(), q.get())
                            np.testing.assert_allclose(L, ref, atol=1e-8, rtol=2e-13)
                            self.assertEqual(events, expected * 3)
                            np.testing.assert_array_equal(G["data"], data)
                            G["data"] = np.array(data, copy=True)
                            G["data"].flags.writeable = False
                            D["G_host"] = G["data"]
                            advice.reset_mock()
                            rows = [B.get() for _, _, _, B in gpu._backendTiles(D)]
                            np.testing.assert_array_equal(np.concatenate(rows), data)
                            advice.assert_not_called()
                            G["data"] = np.asarray(src)[idx]
                        del D, p, q
        gpu._releaseCuda(cp)

    def test_larger_streamed_exact_tiles_preserve_tails_folds_and_supervision(self):
        cp = loadCupy()
        for K in (64, 100):
            G, P, Q = fixture(K, M=1027, N=1031)
            G = kernels.foldView(G, 1, 3, 1881)
            data = G["data"].copy()
            y = np.zeros(Q.shape[0], dtype=np.uint8)
            y[::17] = K
            kernels.superQ(Q, y)
            for fixed in (False, True):
                S = functions.sqpState(P, Q, fixed=fixed)
                pr, qr = None if fixed else np.empty_like(P), np.empty_like(Q)
                functions.sqpMap(G, P, Q, pr, qr, S, y)
                D = gpu._tiledBackend(
                    cp,
                    np,
                    G,
                    P,
                    Q,
                    fixed=fixed,
                    max_bytes=1025 * G["data"][0].nbytes,
                    exact=True,
                    prefetch=False,
                    mixed=False,
                    supervision=gpu._supervisionBytes(np, y),
                )
                gpu._prepareSupervision(D, y)
                W = D["tiled"]
                m, n = W["m"], W["n"]
                self.assertEqual(n, {64: 1031, 100: 515}[K])
                self.assertEqual(W["qn"], D["N"])
                self.assertFalse(any(key.endswith("32") for key in W))
                r = gpu._tiledRows(D["M"], D["N"], K, True, defaults.GPU_SQP_WORKSPACE_BYTES)
                self.assertLess(r, n)
                W["m"], W["n"] = min(r, D["chunk"]), r
                p, q = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                fn = D["map_q" if fixed else "map"]
                if fixed:
                    fn(D, D["P"], D["Q"], q)
                else:
                    fn(D, D["P"], D["Q"], p, q)
                pp, qq = None if fixed else p.get(), q.get()
                W["m"], W["n"] = m, n
                stream = cp.cuda.Stream(non_blocking=True)
                blas = cp.cuda.cublas
                handle = cp.cuda.device.get_cublas_handle()
                math = blas.getMathMode(handle)
                try:
                    blas.setMathMode(handle, blas.CUBLAS_TENSOR_OP_MATH)
                    with stream:
                        W["g"].fill(cp.nan)
                        W["h"].fill(cp.nan)
                        q.fill(cp.nan)
                        if fixed:
                            fn(D, D["P"], D["Q"], q)
                        else:
                            p.fill(cp.nan)
                            fn(D, D["P"], D["Q"], p, q)
                    stream.synchronize()
                    with self.subTest(K=K, fixed=fixed):
                        self.assertEqual(blas.getMathMode(handle), blas.CUBLAS_TENSOR_OP_MATH)
                        np.testing.assert_allclose(q.get(), qq, atol=5e-10, rtol=5e-9)
                        np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                        np.testing.assert_allclose(q.get()[y > 0], Q[y > 0], atol=2e-16, rtol=0)
                        np.testing.assert_array_equal(D["P"].get(), P)
                        np.testing.assert_array_equal(D["Q"].get(), Q)
                        np.testing.assert_array_equal(G["data"], data)
                        if not fixed:
                            np.testing.assert_allclose(p.get(), pp, atol=5e-10, rtol=5e-9)
                            np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                        assertValid(P if fixed else p.get(), q.get())
                        L = D["likelihood"](D, D["P"] if fixed else p, q)
                        ref = kernels.loglikeMissing(G, P if fixed else p.get(), q.get())
                        np.testing.assert_allclose(L, ref, atol=1e-8, rtol=2e-13)
                finally:
                    blas.setMathMode(handle, math)
                del D, W, p, q
        gpu._releaseCuda(cp)

    def test_streamed_q_spans_preserve_maps_with_tails_folds_and_supervision(self):
        cp = loadCupy()
        for gl in (False, True):
            G, P, Q = fixture(128, gl, 263, 527)
            if gl:
                G["data"][:7, :11] = np.array([1, 0.05, 1], dtype=np.float32) / 2.05
            G = kernels.foldView(G, 1, 3, 1881)
            G["mapped"] = True
            data = G["data"].copy()
            y = np.zeros(Q.shape[0], dtype=np.uint8)
            y[::17] = 128
            kernels.superQ(Q, y)
            for fixed in (False, True):
                S = functions.sqpState(P, Q, fixed=fixed)
                pr, qr = None if fixed else np.empty_like(P), np.empty_like(Q)
                functions.sqpMap(G, P, Q, pr, qr, S, y)
                for prefetch in (False, True):
                    D = gpu._tiledBackend(
                        cp,
                        np,
                        G,
                        P,
                        Q,
                        gl=gl,
                        fixed=fixed,
                        max_bytes=19 * G["data"][0].nbytes,
                        exact=True,
                        prefetch=prefetch,
                    )
                    gpu._prepareSupervision(D, y)
                    W = D["tiled"]
                    if prefetch:
                        self.assertTrue(D.get("async_tiles", False))
                        D["cache_rows"] = min(2 * D["chunk"], D["M"])
                    p, q = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    fn = D["sqp_q" if fixed else "sqp"] if gl else D["map_q" if fixed else "map"]
                    W["qn"] = W["n"]
                    if fixed:
                        fn(D, D["P"], D["Q"], q)
                    else:
                        fn(D, D["P"], D["Q"], p, q)
                    pp, qq = None if fixed else p.get(), q.get()
                    W["qn"] = 2 * W["n"]
                    self.assertLess(W["qn"], D["N"])
                    mt = (D["M"] + W["m"] - 1) // W["m"]
                    nt = (D["N"] + W["n"] - 1) // W["n"]
                    stream = cp.cuda.Stream(non_blocking=True)
                    blas = cp.cuda.cublas
                    handle = cp.cuda.device.get_cublas_handle()
                    math = blas.getMathMode(handle)
                    try:
                        blas.setMathMode(handle, blas.CUBLAS_TENSOR_OP_MATH)
                        for _ in range(2):
                            if prefetch:
                                D["cache_ready"] = False
                            outer = Mock(wraps=W["outer"])
                            with (
                                patch.object(
                                    gpu, "_backendTiles", wraps=gpu._backendTiles
                                ) as tiles,
                                patch.dict(W, {"outer": outer}),
                            ):
                                with stream:
                                    W["g"].fill(cp.nan)
                                    W["h"].fill(cp.nan)
                                    q.fill(cp.nan)
                                    if fixed:
                                        fn(D, D["P"], D["Q"], q)
                                    else:
                                        p.fill(cp.nan)
                                        fn(D, D["P"], D["Q"], p, q)
                                stream.synchronize()
                            with self.subTest(gl=gl, fixed=fixed, prefetch=prefetch):
                                self.assertEqual(tiles.call_count, 2 + int(not fixed))
                                self.assertEqual(outer.call_count, mt * (2 + (0 if fixed else nt)))
                                self.assertEqual(
                                    blas.getMathMode(handle), blas.CUBLAS_TENSOR_OP_MATH
                                )
                                np.testing.assert_array_equal(q.get(), qq)
                                np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                                np.testing.assert_allclose(
                                    q.get()[y > 0], Q[y > 0], atol=2e-16, rtol=0
                                )
                                np.testing.assert_array_equal(D["P"].get(), P)
                                np.testing.assert_array_equal(D["Q"].get(), Q)
                                np.testing.assert_array_equal(G["data"], data)
                                if not fixed:
                                    np.testing.assert_array_equal(p.get(), pp)
                                    np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                                assertValid(P if fixed else p.get(), q.get())
                    finally:
                        blas.setMathMode(handle, math)
                    del D, W, p, q
        gpu._releaseCuda(cp)

    def test_large_tiles_match_cpu_blas_with_both_tails(self):
        cp = loadCupy()
        for K in (32, 64):
            for gl in (False, True):
                G, P, Q = fixture(K, gl, 1027, 1031)
                S = functions.sqpState(P, Q)
                pr, qr = np.empty_like(P), np.empty_like(Q)
                functions.sqpMap(G, P, Q, pr, qr, S)
                D = gpu._tiledBackend(cp, np, G, P, Q, gl=gl)
                p, q = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                (D["sqp"] if gl else D["map"])(D, D["P"], D["Q"], p, q)
                with self.subTest(K=K, gl=gl):
                    np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                    np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                    assertValid(p.get(), q.get())
                del D, p, q
        gpu._releaseCuda(cp)

    def test_high_k_maps_match_cpu_blas(self):
        cp = loadCupy()
        for K in (17, 24, 32, 33, 64, 127, 128):
            for gl in (False, True):
                G, P, Q = fixture(K, gl)
                S = functions.sqpState(P, Q)
                pr, qr = np.empty_like(P), np.empty_like(Q)
                functions.sqpMap(G, P, Q, pr, qr, S)
                D = gpu._tiledBackend(cp, np, G, P, Q, gl=gl)
                p, q = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                (D["sqp"] if gl else D["map"])(D, D["P"], D["Q"], p, q)
                with self.subTest(K=K, gl=gl):
                    np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                    np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                    self.assertGreater(np.max(np.abs(qr - Q)), 1e-4)
                    assertValid(p.get(), q.get())
                del D, p, q
        gpu._releaseCuda(cp)

    def test_streamed_maps_preserve_folds_supervision_and_projection(self):
        cp = loadCupy()
        for gl in (False, True):
            G, P, Q = fixture(128, gl)
            G = kernels.foldView(G, 1, 3, 1881)
            for fixed in (False, True):
                y = np.zeros(Q.shape[0], dtype=np.uint8)
                y[::17] = 128
                kernels.superQ(Q, y)
                S = functions.sqpState(P, Q, fixed=fixed)
                pr, qr = None if fixed else np.empty_like(P), np.empty_like(Q)
                functions.sqpMap(G, P, Q, pr, qr, S, y)
                for stream in (False, True):
                    args = {"max_bytes": 19 * G["data"][0].nbytes, "exact": True} if stream else {}
                    D = gpu._tiledBackend(cp, np, G, P, Q, gl=gl, fixed=fixed, **args)
                    gpu._prepareSupervision(D, y)
                    p, q = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    fn = D["sqp_q" if fixed else "sqp"] if gl else D["map_q" if fixed else "map"]
                    if fixed:
                        fn(D, D["P"], D["Q"], q)
                    else:
                        fn(D, D["P"], D["Q"], p, q)
                    with self.subTest(gl=gl, fixed=fixed, stream=stream):
                        np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                        np.testing.assert_allclose(q.get()[y > 0], Q[y > 0], atol=2e-16, rtol=0)
                        np.testing.assert_array_equal(D["P"].get(), P)
                        if not fixed:
                            np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                        L = D["likelihood"](D, D["P"], D["Q"])
                        self.assertAlmostEqual(L, kernels.loglikeMissing(G, P, Q), places=8)
                        dev, count = gpu._foldDeviance(D, D["P"], D["Q"])
                        ref = kernels.devianceFold(G, P, Q, G["fold"], G["folds"], G["fold_seed"])
                        self.assertAlmostEqual(dev, ref[0], places=8)
                        self.assertEqual(count, ref[1])
                    del D, p, q
        gpu._releaseCuda(cp)

    def test_signed_gl_curvature_matches_direct_derivatives(self):
        cp = loadCupy()
        G, P, Q = fixture(128, True)
        G["data"][:7, :11] = [1, 0.05, 1]
        D = gpu._tiledBackend(cp, np, G, P, Q, gl=True)
        W = D["tiled"]
        g, h = W["g"][:11], W["h"][:11]
        g.fill(0)
        h.fill(0)
        gpu._tiledStats(D, D["G"], D["P"][:7], D["Q"][:11], 0, 0, g, h, True, False)
        prob = np.clip(P[:7] @ Q[:11].T, 1e-5, 1 - 1e-5)
        l0, l1, l2 = G["data"][0, 0].astype(np.float64)
        a = l0 - 2 * l1 + l2
        den = l0 * (1 - prob) ** 2 + 2 * l1 * prob * (1 - prob) + l2 * prob**2
        s = (2 * (l1 - l0) + 2 * a * prob) / den
        w = s * s - 2 * a / den
        self.assertTrue(np.any(w < 0))
        i, j = np.triu_indices(128)
        np.testing.assert_allclose(g.get(), s.T @ P[:7], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(h.get(), w.T @ (P[:7, i] * P[:7, j]), atol=1e-12, rtol=1e-12)
        del D, W, g, h
        gpu._releaseCuda(cp)

    def test_mixed_gl_statistics_preserve_boundaries_curvature_and_tails(self):
        cp = loadCupy()
        eps = np.finfo(np.float32).eps
        gamma = 16 * eps / (1 - 16 * eps)
        for K in (17, 32, 64, 128):
            rng = np.random.default_rng(20261008 + K)
            M, N = 143, 149
            P = rng.uniform(0.1, 0.9, (M, K))
            Q = rng.dirichlet(np.ones(K), N)
            Q[:K] = np.eye(K) * (1 - K * 1e-5) + 1e-5
            L = rng.dirichlet([0.3, 0.4, 0.3], (M, N)).astype(np.float32)
            P[0], P[1], P[2], P[4], P[5] = 1e-5, 1 - 1e-5, 0.5, 0.5, 0.5
            L[0], L[1], L[2], L[3] = [0, 0, 1], [1, 0, 0], [0.49, 0.02, 0.49], np.float32(1 / 3)
            L[4], L[5] = [0.3333334, 0.3333332, 0.3333334], [0.3333332, 0.3333334, 0.3333332]
            L[:, -1] = np.float32(1 / 3)
            G = kernels.likelihoodData(L)
            G["data"][6] = [-0.0, 0.0, 1.0]
            G["data"][7, ::2, 0] *= -1
            D = gpu._likelihoodResidentBackend(cp, np, G, P, Q, mixed=True)
            W = D["tiled"]
            a, b = np.triu_indices(K)
            for q_side in (True, False):
                owner, source = (N, M) if q_side else (M, N)
                step, tile = (41, 37) if q_side else (37, 41)
                for lo in range(0, owner, step):
                    hi = min(lo + step, owner)
                    g, h = W["g"][: hi - lo], W["h"][: hi - lo]
                    g.fill(0)
                    h.fill(0)
                    gr, hr = np.zeros(g.shape), np.zeros(h.shape)
                    ga, ha = np.zeros(g.shape), np.zeros(h.shape)
                    for i in range(0, source, tile):
                        j = min(i + tile, source)
                        m0, n0 = (i, lo) if q_side else (lo, i)
                        m1, n1 = (j, hi) if q_side else (hi, j)
                        p, q = D["P"][m0:m1], D["Q"][n0:n1]
                        pp, qq = P[m0:m1], Q[n0:n1]
                        pm, qm = pp.astype(np.float32), qq.astype(np.float32)
                        cp.copyto(W["p32"][: p.shape[0]], p, casting="unsafe")
                        cp.copyto(W["q32"][: q.shape[0]], q, casting="unsafe")
                        s = W["s32"][: p.shape[0] * q.shape[0]].reshape(p.shape[0], q.shape[0])
                        cp.matmul(W["p32"][: p.shape[0]], W["q32"][: q.shape[0]].T, out=s)
                        prob = s.get()
                        ideal = pm.astype(float) @ qm.astype(float).T
                        dot = (K + 2) * eps / (1 - (K + 2) * eps)
                        self.assertTrue(np.all(np.abs(prob - ideal) <= dot * np.abs(ideal)))
                        guard = (prob < np.float32(1e-3)) | (
                            prob > np.float32(1) - np.float32(1e-3)
                        )
                        prob = np.clip(
                            np.where(guard, pp @ qq.T, prob.astype(float)), 1e-5, 1 - 1e-5
                        )
                        x = G["data"][m0:m1, n0:n1].astype(float)
                        mask = np.signbit(x[..., 0]) | (
                            (x[..., 0] == x[..., 1]) & (x[..., 1] == x[..., 2])
                        )
                        x[mask] = 1 / 3
                        u = 1 - prob
                        c = x[..., 0] - 2 * x[..., 1] + x[..., 2]
                        den = x[..., 0] * u * u + 2 * x[..., 1] * prob * u + x[..., 2] * prob * prob
                        sr = (2 * (x[..., 1] - x[..., 0]) + 2 * c * prob) / den
                        wr = sr * sr - 2 * c / den
                        sr[mask], wr[mask] = 0, 0

                        # Include cancelled operands in the derivative rounding bounds.
                        coeff = np.abs(x[..., 0]) + 2 * np.abs(x[..., 1]) + np.abs(x[..., 2])
                        num = 2 * (np.abs(x[..., 1]) + np.abs(x[..., 0])) + 2 * coeff * np.abs(prob)
                        sb = gamma * (num / den + np.abs(sr))
                        wb = gamma * (sr * sr + 2 * np.abs(c) / den + 2 * coeff / den)
                        wb += (2 * np.abs(sr) + sb) * sb
                        gpu._tiledStats(
                            D, D["G"], p, q, m0, n0, g, h, q_side, True, copy_p=False, copy_q=False
                        )
                        s, w = (
                            W["s32"][: sr.size].get().reshape(sr.shape),
                            W["w32"][: sr.size].get().reshape(sr.shape),
                        )
                        with self.subTest(K=K, q_side=q_side, m0=m0, n0=n0):
                            np.testing.assert_array_equal(s[mask], 0)
                            np.testing.assert_array_equal(w[mask], 0)
                            self.assertTrue(np.all(np.abs(s - sr) <= sb))
                            self.assertTrue(np.all(np.abs(w - wr) <= wb))
                            np.testing.assert_allclose(s[guard], sr[guard], rtol=2e-6, atol=1e-6)
                            np.testing.assert_allclose(w[guard], wr[guard], rtol=2e-6, atol=1e-6)
                            if m0 == 0 and n0 == 0:
                                self.assertTrue(
                                    np.all(w[2] < 0) and np.all(w[4] < 0) and np.all(w[5] > 0)
                                )
                        f = pm if q_side else qm
                        z = (f[:, a] * f[:, b]).astype(float)
                        s, w, f = s.astype(float), w.astype(float), f.astype(float)
                        ss, ww = (s.T, w.T) if q_side else (s, w)
                        gr += ss @ f
                        hr += ww @ z
                        ga += np.abs(ss) @ np.abs(f)
                        ha += np.abs(ww) @ np.abs(z)
                    with self.subTest(K=K, q_side=q_side, lo=lo):
                        self.assertTrue(np.all(np.abs(g.get() - gr) <= 64 * eps * ga + 1e-6))
                        self.assertTrue(np.all(np.abs(h.get() - hr) <= 64 * eps * ha + 1e-6))
            weights = W["weights32"]

            def check(*args, **kwargs):
                self.assertEqual(args[2][-2].dtype, cp.float64)
                self.assertEqual(args[2][-1].dtype, cp.float64)
                return weights(*args, **kwargs)

            p, q = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
            with patch.dict(W, weights32=check), self.subTest(K=K):
                D["sqp"](D, D["P"], D["Q"], p, q, True)
                assertValid(p.get(), q.get())
                np.testing.assert_array_equal(D["P"].get(), P)
                np.testing.assert_array_equal(D["Q"].get(), Q)
            del D, W, p, q, g, h
        gpu._releaseCuda(cp)

    def test_high_k_likelihood_em_matches_cpu_and_streaming(self):
        cp = loadCupy()
        G, P, Q = fixture(128, True)
        G = kernels.foldView(G, 1, 3, 1881)
        pr, qr, t = np.empty_like(P), np.empty_like(Q), np.zeros_like(Q)
        kernels.accelP(G, P, pr, Q, t)
        kernels.accelQ(Q, qr, t)
        for fixed in (False, True):
            for stream in (False, True):
                args = {"max_bytes": 19 * G["data"][0].nbytes, "exact": True} if stream else {}
                D = gpu._tiledBackend(cp, np, G, P, Q, gl=True, fixed=fixed, **args)
                p, q = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                if fixed:
                    D["map_q"](D, D["P"], D["Q"], q)
                else:
                    D["map"](D, D["P"], D["Q"], p, q)
                with self.subTest(fixed=fixed, stream=stream):
                    np.testing.assert_allclose(q.get(), qr, atol=2e-12, rtol=2e-12)
                    if not fixed:
                        np.testing.assert_allclose(p.get(), pr, atol=2e-12, rtol=2e-12)
                del D, p, q
        gpu._releaseCuda(cp)

    def test_high_k_likelihood_em_rescue_keeps_valid_monotone_parameters(self):
        cp = loadCupy()
        for fixed in (False, True):
            G, P, Q = fixture(128, True)
            D = gpu._tiledBackend(cp, np, G, P, Q, gl=True, fixed=fixed)
            gpu._prepareOptimizer(D, None, fixed)
            p, q = D["P"], D["Q"]
            L = D["likelihood"](D, p, q)
            L1, first = gpu._likelihoodProposal(
                D, p, q, D["p1"], D["p2"], D["q1"], D["q2"], L, fixed
            )
            po = p if fixed else D["p1" if first else "p2"]
            qo = D["q1" if first else "q2"]
            with self.subTest(fixed=fixed):
                self.assertGreater(L1, L)
                self.assertAlmostEqual(L1, kernels.loglike(G, po.get(), qo.get()), places=8)
                assertValid(po.get(), qo.get())
                np.testing.assert_array_equal(p.get(), P)
                np.testing.assert_array_equal(q.get(), Q)
            del D, p, q, po, qo
        gpu._releaseCuda(cp)

    def test_wide_qn_and_zal_update_every_component(self):
        cp = loadCupy()
        rng = np.random.default_rng(102)
        for K in (17, 32, 33, 64, 127, 128):
            q, q1, q2 = (rng.dirichlet(np.ones(K), 9) for _ in range(3))
            u, v = q1 - q, q2 - 2 * q1 + q
            c = np.clip(-np.sum(u * u) / np.sum(u * v), 1, 100)
            ref = np.clip((1 - c) * q1 + c * q2, 1e-5, 1 - 1e-5)
            ref /= ref.sum(axis=1, keepdims=True)
            x, x1, x2 = (cp.asarray(a) for a in (q, q1, q2))
            gpu._qn(cp, x, x1, x2, x1)
            np.testing.assert_allclose(x1.get(), ref, atol=2e-12, rtol=2e-12)
            v = rng.normal(0, 0.01, (2, 9, K)).astype(np.float32)
            a = np.array([0.3, -0.2], dtype=np.float32)
            d = a[0] * v[0] + a[1] * v[1]
            ref = np.clip(q1 - d.astype(np.float64), 1e-5, 1 - 1e-5)
            ref /= ref.sum(axis=1, keepdims=True)
            x1.set(q1)
            gpu._zalCorrect(cp, x1, cp.asarray(v), cp.asarray(a), True)
            with self.subTest(K=K):
                np.testing.assert_allclose(x1.get(), ref, atol=2e-9, rtol=2e-8)
                np.testing.assert_allclose(x1.get().sum(axis=1), 1, atol=1e-12)
        del x, x1, x2
        gpu._releaseCuda(cp)

    def test_high_k_initialization_supports_both_formats(self):
        loadCupy()
        for gl in (False, True):
            G, _, _ = fixture(128, gl)
            with patch.object(defaults, "ALS_MAX_ITERATIONS", 2):
                p, q = gpu.initializeUnsupervised(G, 128, np.random.default_rng(39))
            with self.subTest(gl=gl):
                self.assertEqual(p.shape, (151, 128))
                self.assertEqual(q.shape, (157, 128))
                assertValid(p, q)

    def test_mixed_called_statistics_remain_close_to_float64_maps(self):
        cp = loadCupy()
        G, P, Q = fixture(128)
        D = gpu._tiledBackend(cp, np, G, P, Q)
        maps = []
        for mixed in (False, True):
            p, q = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
            D["map"](D, D["P"], D["Q"], p, q, mixed)
            maps.append((p.get(), q.get()))
            assertValid(*maps[-1])
        for a, b in zip(*maps):
            np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-4)
        del D, p, q
        gpu._releaseCuda(cp)

    def test_high_k_optimizer_accepts_finite_monotone_updates(self):
        cp = loadCupy()
        for gl in (False, True):
            for fixed in (False, True):
                G, P, Q = fixture(128, gl)
                initial = kernels.loglikeMissing(G, P, Q)
                seen = []
                run = {"iter": 3, "tole": 1e-9, "check": 1, "quiet": True}
                run["save"] = lambda p, q, L, n: seen.append((L, n))
                fn = gpu.likelihoodRun if gl else gpu.sqpRun
                res = fn(G, P, Q, np.full(Q.shape[0], 2.0 * P.shape[0]), None, run, fixed=fixed)
                with self.subTest(gl=gl, fixed=fixed):
                    self.assertGreater(res["like"], initial)
                    self.assertAlmostEqual(res["like"], kernels.loglikeMissing(G, P, Q), places=8)
                    self.assertTrue(all(np.isfinite(L) for L, _ in seen))
                    self.assertTrue(all(a[0] <= b[0] for a, b in zip(seen, seen[1:])))
                    assertValid(P, Q)
        gpu._releaseCuda(cp)
