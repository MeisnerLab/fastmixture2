"""Regression tests for GPU validation and allocation fallbacks."""

__author__ = "Jonas Meisner"

import os
import tempfile
import unittest
import weakref
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import cudaAux, cudaEmpty, loadCupy

from fastmixture2 import defaults, functions, gpu, kernels, utils


### Build one valid small CUDA optimizer boundary
def _state(M=8, N=5, K=3):
    G = kernels.packedGenotypes(np.full((M, (N + 3) // 4), 255, dtype=np.uint8), N)
    P = np.full((M, K), 0.4)
    Q = np.full((N, K), 1.0 / K)
    q_nrm = np.full(N, 2.0 * M)
    return G, P, Q, q_nrm


### Build the small fake CuPy memory surface used by planners
def _cupy(free=0, total=16 << 30):
    pool = SimpleNamespace(free_all_blocks=MagicMock(), used_bytes=lambda: 0, total_bytes=lambda: 0)
    pinned = SimpleNamespace(free_all_blocks=MagicMock())
    runtime = SimpleNamespace(memGetInfo=lambda: (free, total), deviceSynchronize=MagicMock())
    cuda = SimpleNamespace(runtime=runtime, memory=SimpleNamespace(OutOfMemoryError=MemoryError))
    cp = SimpleNamespace(
        cuda=cuda,
        get_default_memory_pool=lambda: pool,
        get_default_pinned_memory_pool=lambda: pinned,
    )
    return cp, pool, pinned


### Check GPU validation and allocation fallbacks
class GpuSafetyTest(unittest.TestCase):
    def test_cuda_scope_bounds_pinned_storage_and_cleans_up_after_errors(self):
        for n in (1, 3):
            for fail in (False, True):
                cp, _, _ = _cupy(free=64 << 30, total=64 << 30)
                cp.cuda.alloc_pinned_memory = MagicMock(
                    side_effect=lambda size: np.empty(size, np.uint8)
                )
                ctx = self.assertRaisesRegex(ValueError, "scope failed") if fail else nullcontext()
                with (
                    self.subTest(threads=n, error=fail),
                    patch.object(defaults, "GPU_TILE_BYTES", 128),
                    ctx,
                ):
                    with ExitStack() as stack:
                        gpu._cudaScope(cp, stack, n)
                        scope = gpu._CUDA_SCOPE.get()
                        pool = scope.get("pool")
                        a = gpu._pinnedPair(cp, 64)
                        refs = [weakref.ref(x) for x in a]
                        self.assertIs(gpu._pinnedPair(cp, 32), a)
                        del a
                        b = gpu._pinnedPair(cp, 128)
                        self.assertTrue(all(ref() is None for ref in refs))
                        self.assertIs(gpu._pinnedPair(cp, 64), b)
                        outside = gpu._pinnedPair(cp, 129)
                        self.assertIs(scope["pin"][1], b)
                        self.assertEqual(scope["pin"][0], 128)
                        self.assertEqual(cp.cuda.alloc_pinned_memory.call_count, 6)
                        refs = [weakref.ref(x) for x in b]
                        del b, outside
                        cp.empty_like = MagicMock(side_effect=MemoryError("Device buffer"))
                        D = dict(
                            cp=cp, np=np, M=10, N=28, K=3, fixed=False, B=np.empty((3, 7), np.uint8)
                        )
                        gpu._prepareAsyncTiles(D, cache=False)
                        self.assertNotIn("pin", scope)
                        self.assertNotIn("async_tiles", D)
                        self.assertIsNone(D["B_host"])
                        if fail:
                            raise ValueError("scope failed")
                self.assertIsNone(gpu._CUDA_SCOPE.get())
                self.assertEqual(scope, {})
                self.assertTrue(all(ref() is None for ref in refs))
                if pool is not None:
                    self.assertTrue(pool._shutdown)

    def test_cuda_calls_reuse_scoped_workers_without_closing_the_pool(self):
        cp, _, _ = _cupy()
        G, P, Q, nrm = _state()
        with (
            patch.dict(os.environ, OMP_NUM_THREADS="3"),
            patch.object(gpu, "_loadCupy", return_value=cp),
        ):
            with ExitStack() as stack:
                gpu._cudaScope(cp, stack, 3)
                pool = gpu._CUDA_SCOPE.get()["pool"]

                def fit(*args):
                    self.assertIs(args[7]["_copy_pool"], pool)
                    return pool.submit(lambda: 42).result()

                for _ in range(2):
                    self.assertEqual(gpu._cudaRun(fit, G, P, Q, nrm, None, {}, None, False), 42)
                    self.assertFalse(pool._shutdown)
            self.assertTrue(pool._shutdown)
        self.assertIsNone(gpu._CUDA_SCOPE.get())

    def test_gpu_mixed_release_preserves_exact_buffers_and_drops_owners(self):
        cp = object()
        drop = ("s32", "w32", "z32", "t32", "p32", "q32", "weights32", "outer32", "cast_outer")
        keep = ("s", "w", "z", "t", "g", "h", "tab", "weights", "outer", "solve")
        cases = (
            (
                "blas",
                "resident",
                10,
                ("p", "q", "w", "z", "t", "weights", "outer", "solve_p"),
                ("s", "g64", "h64", "q_acc", "solve_q", "solve"),
            ),
            ("tiled", "resident", 32, drop, keep),
            ("tiled", "streamed", 32, drop, keep),
            ("tiled", "streamed", 5, drop, keep),
            ("tiled", "streamed", 16, drop, keep),
        )
        for key, mode, k, drop, keep in cases:
            D = {"cp": cp, "mode": mode, "K": k}
            D[key] = {name: np.empty(1) for name in (*drop, *keep)}
            extra = {}
            if key == "blas":
                D["tiled"] = {name: np.empty(1) for name in ("s", "g", "h", "tab")}
                extra = {name: weakref.ref(value) for name, value in D["tiled"].items()}
            if mode == "streamed" and k <= 16:
                D["g_q"], D["H_q"] = D[key]["g"], D[key]["h"]
                drop, keep = tuple(name for name in D[key] if name not in ("g", "h")), ("g", "h")
            dead = [weakref.ref(D[key][name]) for name in drop]
            live = {name: weakref.ref(D[key][name]) for name in keep}

            def release(value, sync=True):
                self.assertIs(value, cp)
                self.assertFalse(sync)
                self.assertTrue(all(ref() is None for ref in dead))
                self.assertTrue(all(ref() is not None for ref in live.values()))
                if mode == "streamed" and k <= 16:
                    self.assertNotIn("tiled", D)
                    self.assertIs(D["g_q"], live["g"]())
                    self.assertIs(D["H_q"], live["h"]())
                else:
                    self.assertEqual(set(D[key]), set(keep))
                    for name, ref in live.items():
                        self.assertIs(D[key][name], ref())
                for name, ref in extra.items():
                    self.assertIs(D["tiled"][name], ref())

            with (
                self.subTest(workspace=key, mode=mode, K=k),
                patch.object(gpu, "_releaseCuda", side_effect=release) as cleanup,
            ):
                gpu._releaseMixed(D)
                cleanup.assert_called_once_with(cp, sync=False)
                gpu._releaseMixed(D)
                cleanup.assert_called_once_with(cp, sync=False)
        with patch.object(gpu, "_releaseCuda") as cleanup:
            for D in ({"cp": cp}, {"cp": cp, "blas": None}, {"cp": cp, "tiled": {}}):
                gpu._releaseMixed(D)
            cleanup.assert_not_called()

    def test_gpu_final_parameters_share_cpu_output_precision(self):
        p = np.array([[1e-5, 0.123456789123, 0.5], [0.99999, 0.7, 0.3]])
        q = np.array([[0.123456789123, 0.4, 0.476543210877], [1e-5, 0.5, 0.49999]])
        with tempfile.TemporaryDirectory() as dr:
            for fixed in (False, True):
                P = p.copy() if fixed else np.full_like(p, np.nan)
                Q = np.full_like(q, np.nan)
                dp = SimpleNamespace(get=MagicMock(side_effect=lambda *, out: np.copyto(out, p)))
                dq = SimpleNamespace(get=MagicMock(side_effect=lambda *, out: np.copyto(out, q)))
                save = MagicMock()
                res = gpu._finishCuda(
                    {},
                    P,
                    Q,
                    dp,
                    dq,
                    -123.45678912345678,
                    3,
                    True,
                    "converged",
                    gpu.perf_counter(),
                    save,
                    -1,
                    fixed,
                    {"quiet": True},
                )
                self.assertEqual(dp.get.call_count, int(not fixed))
                dq.get.assert_called_once()
                save.assert_called_once_with(P, Q, res["like"], 3)
                for name, x, host, writer, n in (
                    ("P", p, P, utils.saveP, 3),
                    ("Q", q, Q, utils.saveQ, 2),
                ):
                    np.testing.assert_array_equal(host, x)
                    for info in (False, True):
                        with self.subTest(fixed=fixed, matrix=name, annotated=info):
                            rows = [tuple(f"id{i}_{j}" for j in range(n)) for i in range(len(x))]
                            paths = [Path(dr) / f"{backend}.{name}" for backend in ("cpu", "gpu")]
                            for path, a in zip(paths, (x, host)):
                                writer(path, a, rows=iter(rows) if info else None, chunk=1)
                            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())

    def test_gpu_aux_cache_tracks_cupy_identity(self):
        ### Build one tagged CuPy compilation surface
        def makeCupy(tag):
            mod = SimpleNamespace(get_function=lambda name: f"{tag}:{name}")
            return SimpleNamespace(
                cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)),
                RawModule=MagicMock(return_value=mod),
            )

        cp1, cp2 = makeCupy("a"), makeCupy("b")
        with patch.dict(gpu._AUX_KERNELS, {}, clear=True):
            self.assertEqual(gpu._auxKernels(cp1)["blend"], "a:blend")
            self.assertEqual(gpu._auxKernels(cp2)["blend"], "b:blend")
            self.assertEqual(gpu._auxKernels(cp1)["blend"], "a:blend")
        cp1.RawModule.assert_called_once()
        cp2.RawModule.assert_called_once()

    def test_gpu_eig_svd_rejects_selected_rank_deficiency(self):
        X = np.ones((8, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            gpu._eigSVD(np, X, 2)

    def test_gpu_svd_tiles_bound_marker_storage(self):
        M, N, K = 7, 257, 3
        G = _state(M, N, K)[0]
        L = kernels.likelihoodData(np.full((M, N, 3), 1.0 / 3.0, dtype=np.float32))
        kern = {
            n: None
            for n in ("decode_centered_packed", "center_likelihood", "estimate_likelihood_freq")
        }
        for X in (G, L):
            gl = kernels.isLikelihood(X)
            width = (16 if gl else 4) * N
            for rows in (3, 11):
                with (
                    self.subTest(gl=gl, rows=rows),
                    patch.object(gpu, "_auxKernels", return_value=kern),
                ):
                    T = gpu._svdTiles(np, np, X, None, K, rows * width)
                n = min(M, rows)
                self.assertEqual(T["chunk"], n)
                self.assertEqual(T["B"].shape[0], n)
                self.assertEqual(T["X"].shape, (n, N))
                self.assertEqual(T["f"].shape, (n,))

    def test_gpu_svd_tiles_are_released_before_als(self):
        M, N, K = 8, 5, 3
        G, P, Q, _ = _state(M, N, K)
        L = kernels.likelihoodData(np.full((M, N, 3), 1.0 / 3.0, dtype=np.float32))
        for X in (G, L):
            for m in (4, M):
                refs = []

                def tiles(*_args):
                    a = np.empty((3, N), dtype=np.float32)
                    refs.append(weakref.ref(a))
                    return {"X": a}

                def svd(*_args, progress=None):
                    self.assertIsNotNone(refs[0]())
                    return np.ones((m, K - 1)), np.ones(K - 1), np.ones((N, K - 1))

                def project(*_args):
                    self.assertIsNotNone(refs[0]())
                    return np.ones((M, K - 1))

                def als(*_args, **_kwargs):
                    self.assertIsNone(refs[0]())
                    return P, Q

                with (
                    self.subTest(gl=kernels.isLikelihood(X), markers=m),
                    patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 1),
                    patch.object(defaults, "INITIALIZATION_MARKERS", m),
                    patch.object(gpu, "_svdTiles", new=tiles),
                    patch.object(gpu, "_randomSVD", new=svd),
                    patch.object(gpu, "_projectSVD", new=project),
                    patch.object(utils, "factorALS", new=als),
                    patch.object(utils, "factorSub", new=als),
                ):
                    p, q = gpu._initializeUnsupervised(
                        np,
                        np,
                        utils,
                        X,
                        K,
                        np.random.default_rng(1),
                        True,
                        np.full(M, 0.5),
                        run={"iter": 0},
                    )
                self.assertIs(p, P)
                self.assertIs(q, Q)

    def test_gpu_svd_releases_cached_workspace_before_final_factor(self):
        M, N, K, chunk = 8, 5, 2, 3
        refs = []

        def track(a):
            refs.append(weakref.ref(a))
            return a

        cp, _, _ = _cupy(free=8 << 30)
        cp.float32, cp.uint8 = np.float32, np.uint8
        cp.asarray = cp.asnumpy = np.asarray
        cp.zeros = lambda *a, **kw: track(np.zeros(*a, **kw))
        cp.empty = lambda *a, **kw: track(np.empty(*a, **kw))
        cp.empty_like = lambda *a, **kw: track(np.empty_like(*a, **kw))
        cp.matmul = np.matmul
        src = np.ones((M, N), dtype=np.float32)
        T = {"M": M, "N": N, "L": 2, "gl": False, "chunk": chunk}
        T.update(B=np.empty((chunk, 2), dtype=np.uint8), X=src[:chunk], f=np.empty(chunk))

        def rows(_T, _s, cache=None):
            x = src if cache is None else cache
            for b in range(0, M, chunk):
                e = min(b + chunk, M)
                yield b, e, x[b:e]

        def svd(_cp, x, k=None):
            if k is not None:
                self.assertEqual(len(refs), 3)
                self.assertTrue(all(r() is None for r in refs))
            n = x.shape[1] if k is None else k
            s = np.ones(n) if k is not None else [SimpleNamespace(get=lambda: 1.0)] * n
            return np.ones((x.shape[0], n)), s, np.eye(x.shape[1], n)

        for power in (0, 1):
            refs.clear()
            with (
                self.subTest(power=power),
                patch.object(gpu, "_svdRows", new=rows),
                patch.object(gpu, "_eigSVD", new=svd),
            ):
                U, S, V = gpu._randomSVD(cp, np, T, None, K, power, np.random.default_rng(1))
            self.assertEqual((U.shape, S.shape, V.shape), ((M, K), (K,), (N, K)))

    def test_gpu_svd_rejects_fold_before_loading_cupy(self):
        G, _, _, _ = _state()
        G = kernels.foldView(G, 0, 2, 7)
        with (
            patch.object(gpu, "_loadCupy", side_effect=AssertionError("CuPy loaded")),
            self.assertRaisesRegex(ValueError, "not mask-aware"),
        ):
            gpu.initializeUnsupervised(G, 3, np.random.default_rng(1))

    def test_gpu_optimizer_boundary_precedes_cupy(self):
        G, P, Q, q_nrm = _state()
        bad = P.astype(np.float32)
        with (
            patch.object(gpu, "_loadCupy", side_effect=AssertionError("CuPy loaded")),
            self.assertRaisesRegex(ValueError, "float64"),
        ):
            gpu.sqpRun(G, bad, Q, q_nrm, None, {"iter": 1, "tole": 0.0, "check": 1})

        P[0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "outside their bounds"):
            gpu._validateInputs(G, P, Q, q_nrm, None)

    def test_gpu_optimizer_boundary_matches_cpu_invariants(self):
        G, P, Q, q_nrm = _state()
        Q[0, 0] += 2e-10
        with self.assertRaisesRegex(ValueError, "simplex"):
            gpu._validateInputs(G, P, Q, q_nrm, None)
        Q[0] = 1.0 / Q.shape[1]
        q_nrm[0] += 1.0
        with self.assertRaisesRegex(ValueError, "within \\(0, 2M\\]"):
            gpu._validateInputs(G, P, Q, q_nrm, None)
        G["samples"] = True
        with (
            patch.object(gpu, "_loadCupy", side_effect=AssertionError("CuPy loaded")),
            self.assertRaisesRegex(ValueError, "sample count"),
        ):
            gpu.initializeUnsupervised(G, 3, np.random.default_rng(1))

    def test_optimizer_boundaries_share_fold_validation(self):
        G, P, Q, q_nrm = _state()
        G.update(folds=3, fold_seed=17)
        with self.assertRaisesRegex(ValueError, "fold metadata is incomplete"):
            kernels.validateOptimizerState(G, P, Q, q_nrm, None)
        with self.assertRaisesRegex(ValueError, "fold metadata is incomplete"):
            gpu._validateInputs(G, P, Q, q_nrm, None)

    def test_gpu_supervision_is_compact(self):
        y = np.array([1, 0, 3, 2, 0], dtype=np.uint8)
        D = {"np": np, "cp": np, "K": 3}
        gpu._prepareSupervision(D, y)
        self.assertEqual(D["y_idx"].nbytes + D["y_val"].nbytes, gpu._supervisionBytes(np, y))
        self.assertNotIn("y_q", D)

    def test_gpu_blas_maps_reuse_p_and_convert_updated_supervised_q(self):
        p = np.array([[0.2, 0.8], [0.4, 0.6], [0.7, 0.3]])
        q = np.array([[0.25, 0.75], [0.6, 0.4]])
        G = np.array([[0, 1], [2, 1], [1, 0]])
        po, qo = np.empty_like(p), np.empty_like(q)
        copies, stats = [], []

        ### Record mirror conversions while keeping real array arithmetic
        def copyto(out, x, **kwargs):
            if out is W["p"] or out is W["q"]:
                copies.append(("p" if out is W["p"] else "q", x.copy()))
            np.copyto(out, x, **kwargs)

        def weights(_grid, _block, args):
            _G, m, n, _stride, m0, n0, s, w = args
            d = G[m0 : m0 + m, n0 : n0 + n].astype(np.float32)
            h = s.copy()
            s[:] = d / h - (2 - d) / (1 - h)
            w[:] = d / (h * h) + (2 - d) / ((1 - h) * (1 - h))

        def outer(_grid, _block, args):
            _n, x, z = args
            i, j = np.triu_indices(x.shape[1])
            z[:] = x[:, i] * x[:, j]

        def solveQ(_grid, _block, args):
            stats.append((True, args[3].copy(), args[4].copy()))
            args[-1][:] = (0.3, 0.7)

        def solveP(_grid, _block, args):
            _n, x, g, h, out = args
            stats.append((False, g.copy(), h.copy()))
            out[:] = x + 1e-3 * g

        def superQ(_D, out):
            out[0] = (1.0, 0.0)

        blas = SimpleNamespace(
            getPointerMode=lambda _h: 0,
            getMathMode=lambda _h: 0,
            setPointerMode=lambda *_args: None,
            setMathMode=lambda *_args: None,
            CUBLAS_POINTER_MODE_HOST=0,
            CUBLAS_DEFAULT_MATH=0,
        )
        cp = SimpleNamespace(
            empty=np.empty,
            empty_like=np.empty_like,
            float32=np.float32,
            float64=np.float64,
            matmul=np.matmul,
            copyto=copyto,
            cuda=SimpleNamespace(cublas=blas, device=SimpleNamespace(get_cublas_handle=lambda: 0)),
        )
        D = {
            "cp": cp,
            "np": np,
            "M": p.shape[0],
            "N": q.shape[0],
            "K": q.shape[1],
            "P": p,
            "Q": q,
            "G": G,
            "V": object(),
            "dims": (*G.shape, G.shape[1]),
            "L": G.shape[1],
        }

        def add(_grid, _block, args):
            x, ng, nh, g, h, first = args
            a, b = x[:ng].reshape(g.shape), x[ng : ng + nh].reshape(h.shape)
            if first:
                np.copyto(g, a)
                np.copyto(h, b)
            else:
                g += a
                h += b

        kern = {
            "add_stats32": add,
            "packed_weights32": weights,
            "outer32": outer,
            "accumulate_q_packed": None,
            "solve_q_statistics": solveQ,
            "solve_p_statistics": solveP,
        }
        W = D["blas"] = gpu._blasWorkspace(D, kern)
        W["m"], W["n"] = 2, 1
        with patch.object(gpu, "_superQ", side_effect=superQ):
            gpu._residentMap(D, p, q, po, qo, mixed=True)
        self.assertEqual([name for name, _ in copies], ["p", "q", "q"])
        np.testing.assert_array_equal(copies[-1][1], qo)
        np.testing.assert_array_equal(qo, ((1.0, 0.0), (0.3, 0.7)))

        # Check both contractions after the shared scratch has been overwritten
        for q_side in (True, False):
            x = p if q_side else qo
            prob = p @ (q if q_side else qo).T
            s = G / prob - (2 - G) / (1 - prob)
            w = G / prob**2 + (2 - G) / (1 - prob) ** 2
            i, j = np.triu_indices(x.shape[1])
            refs = ((s.T if q_side else s) @ x, (w.T if q_side else w) @ (x[:, i] * x[:, j]))
            for a, ref in enumerate(refs, 1):
                got = np.concatenate([row[a] for row in stats if row[0] == q_side])
                np.testing.assert_allclose(got, ref, atol=2e-5, rtol=2e-6)

        ### P statistics must consume the updated Q mirror
        p32, q32 = p.astype(np.float32), qo.astype(np.float32)
        h = p32 @ q32.T
        d = G.astype(np.float32)
        g = (d / h - (2 - d) / (1 - h)) @ q32
        np.testing.assert_allclose(po, p + 1e-3 * g.astype(np.float64), atol=2e-9, rtol=0)

        # Standalone P maps must refresh both mirrors
        p = 0.5 * p + 0.2
        copies.clear()
        gpu._blasMap(D, p, qo, po, False)
        self.assertEqual([name for name, _ in copies], ["p", "q"])
        np.testing.assert_array_equal(W["p"], p.astype(np.float32))
        h = p.astype(np.float32) @ q32.T
        g = (d / h - (2 - d) / (1 - h)) @ q32
        np.testing.assert_allclose(po, p + 1e-3 * g.astype(np.float64), atol=2e-9, rtol=0)

    def test_gpu_high_k_projection_omits_unused_streams(self):
        M, N, K = 8, 5, 17
        G = kernels.likelihoodData(np.full((M, N, 3), 1 / 3, dtype=np.float32))
        P, Q = np.full((M, K), 0.4), np.full((N, K), 1 / K)

        def compileKernels(_cp, _K, _block, names, **_kwargs):
            return {name: MagicMock() for name in names}, 0.0

        for fixed in (True, False):
            cuda = SimpleNamespace(
                Stream=MagicMock(),
                Event=MagicMock(),
                runtime=SimpleNamespace(deviceSynchronize=lambda: None),
            )
            cp = SimpleNamespace(
                asarray=np.asarray,
                empty=cudaEmpty,
                float64=np.float64,
                float32=np.float32,
                cuda=cuda,
            )
            with (
                self.subTest(fixed=fixed),
                patch.object(gpu, "_compileKernels", side_effect=compileKernels),
            ):
                D = gpu._tiledBackend(cp, np, G, P, Q, gl=True, fixed=fixed)
            self.assertNotIn("batch_map", D)
            self.assertIs(D["map_q"], gpu._residentEmQMap)
            if fixed:
                cuda.Stream.assert_not_called()
                cuda.Event.assert_not_called()
                self.assertTrue(all(name not in D for name in ("q_stream", "map_ready", "q_done")))
                self.assertIsNone(D["map"])
            else:
                cuda.Stream.assert_called_once_with(non_blocking=True)
                self.assertEqual(cuda.Event.call_count, 2)
                self.assertTrue(all(name in D for name in ("q_stream", "map_ready", "q_done")))

    def test_gpu_backend_planning_reserves_supervision(self):
        G, P, Q, _ = _state(M=200, N=100, K=3)
        y = np.ones(Q.shape[0], dtype=np.uint8)
        total = 16 << 30
        reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
        params = 8 * (P.size + Q.size) + gpu._optimizerBytes(P.shape[0], Q.shape[0], Q.shape[1])
        base = G["data"].nbytes + params + 8 * P.shape[0] + (64 << 20)
        cp, _, _ = _cupy(base + reserve + gpu._supervisionBytes(np, y) - 1, total)
        with (
            patch.object(gpu, "_residentBackend", return_value="resident") as resident,
            patch.object(gpu, "_streamedBackend", return_value="streamed"),
            patch.object(gpu, "_prepareOptimizer", side_effect=lambda D, *_args: D),
        ):
            out = gpu._selectBackend(cp, np, G, P, Q, {}, y=y)
        self.assertEqual(out, "streamed")
        resident.assert_not_called()

    def test_gpu_streamed_retry_reaches_one_small_tile(self):
        G, P, Q, _ = _state(M=4, N=5, K=3)
        cp, _, _ = _cupy()
        seen = []

        ### Record and reject oversized streamed tiles
        def streamed(_cp, _np, _G, _P, _Q, **kwargs):
            seen.append((kwargs["max_bytes"], kwargs["exact"]))
            if kwargs["max_bytes"] > 2:
                raise MemoryError
            return "streamed"

        with patch.object(defaults, "gpuTileBytes", return_value=8):
            with patch.object(gpu, "_prepareOptimizer", side_effect=lambda D, *_args: D):
                out = gpu._streamedRetry(cp, np, streamed, G, P, Q, {}, False, 0)
        self.assertEqual(out, "streamed")
        self.assertEqual(seen, [(8, True), (4, True), (2, True)])

    def test_gpu_streamed_constructor_honors_subfloor_retry_limit(self):
        G, P, Q, _ = _state(M=4, N=5, K=3)
        cuda = SimpleNamespace(runtime=SimpleNamespace(deviceSynchronize=lambda: None))
        cp = SimpleNamespace(
            asarray=np.asarray, empty=np.empty, float64=np.float64, uint8=np.uint8, cuda=cuda
        )

        ### Return one inert compiled kernel set
        def compileKernels(_cp, _K, _block, names, **_kwargs):
            return {name: MagicMock() for name in names}, 0.0

        with patch.object(gpu, "_compileKernels", side_effect=compileKernels):
            D = gpu._streamedBackend(cp, np, G, P, Q, max_bytes=2, exact=True)
        self.assertTrue(D["chunk"] == 1 and D["B"].nbytes == 2)

    def test_gpu_streamed_retry_reports_irreducible_oom(self):
        G, P, Q, _ = _state(M=4, N=5, K=3)
        cp, _, _ = _cupy()

        ### Reject every streamed allocation
        def streamed(*_args, **_kwargs):
            raise MemoryError

        with (
            patch.object(defaults, "gpuTileBytes", return_value=2),
            self.assertRaisesRegex(ValueError, "one packed genotype marker tile"),
        ):
            gpu._streamedRetry(cp, np, streamed, G, P, Q, {}, False, 0)

    def test_gpu_streamed_retry_includes_optimizer_allocations(self):
        G, P, Q, _ = _state(M=4, N=5, K=3)
        cp, _, _ = _cupy()
        seen = []

        ### Record one streamed retry size
        def streamed(_cp, _np, _G, _P, _Q, **kwargs):
            seen.append(kwargs["max_bytes"])
            return {"size": kwargs["max_bytes"]}

        ### Reject optimizer storage above the final retry size
        def prepare(D, *_args):
            if D["size"] > 2:
                raise MemoryError
            return D

        with (
            patch.object(defaults, "gpuTileBytes", return_value=8),
            patch.object(gpu, "_prepareOptimizer", side_effect=prepare),
        ):
            out = gpu._streamedRetry(cp, np, streamed, G, P, Q, {}, False, 0)
        self.assertEqual(out["size"], 2)
        self.assertEqual(seen, [8, 4, 2])

    def test_cuda_flat_likelihoods_are_neutral_when_available(self):
        cp = loadCupy()
        M, N, K = 16, 11, 3
        flat = np.float32(1.0 / 3.0)
        G = kernels.likelihoodData(np.full((M, N, 3), flat, dtype=np.float32), check=False)
        rng = np.random.default_rng(41)
        P = rng.uniform(0.1, 0.9, (M, K))
        Q = rng.random((N, K))
        Q /= Q.sum(axis=1, keepdims=True)
        D = gpu._likelihoodResidentBackend(cp, np, G, P, Q)
        p1, q1 = cp.empty_like(D["P"]), cp.empty_like(D["Q"])

        gpu._residentEmMap(D, D["P"], D["Q"], p1, q1)
        np.testing.assert_allclose(cp.asnumpy(p1), P, atol=2e-15, rtol=0.0)
        np.testing.assert_allclose(cp.asnumpy(q1), Q, atol=2e-15, rtol=0.0)
        gpu._residentMap(D, D["P"], D["Q"], p1, q1)
        np.testing.assert_allclose(cp.asnumpy(p1), P, atol=2e-15, rtol=0.0)
        np.testing.assert_allclose(cp.asnumpy(q1), Q, atol=2e-15, rtol=0.0)

        expected = M * N * np.log(float(flat))
        np.testing.assert_allclose(
            D["likelihood"](D, D["P"], D["Q"]), expected, atol=1e-12, rtol=0.0
        )
        fold, folds, seed = 1, 3, 71
        X = kernels.foldView(G, fold, folds, seed)
        F = gpu._likelihoodResidentBackend(cp, np, X, P, Q)
        got = gpu._foldDeviance(F, F["P"], F["Q"])
        expected_fold = kernels.devianceFold(G, P, Q, fold, folds, seed)
        np.testing.assert_allclose(got, expected_fold, atol=1e-12, rtol=0.0)

        T = gpu._svdTiles(cp, np, G, None, K, 1 << 20)
        np.testing.assert_array_equal(gpu._svdFrequencies(T), np.full(M, -1.0, dtype=np.float32))
        for _, _, X in gpu._svdRows(T):
            self.assertFalse(bool(cp.any(X).get()))

        mix = np.full((2, N, 3), flat, dtype=np.float32)
        mix[0, ::2] = (1.0, 0.0, 0.0)
        H = kernels.likelihoodData(mix, check=False)
        f_ref = np.empty(2, dtype=np.float32)
        kernels.estimateFreq(H, f_ref, empty=-1.0)
        T = gpu._svdTiles(cp, np, H, None, K, 1 << 20)
        np.testing.assert_allclose(gpu._svdFrequencies(T), f_ref, atol=2e-7, rtol=0.0)

        D = gpu._likelihoodStreamedBackend(
            cp, np, G, P, Q, max_bytes=3 * G["data"][0].nbytes, exact=True
        )
        p1, q1 = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
        gpu._streamedEmMap(D, D["P"], D["Q"], p1, q1)
        np.testing.assert_allclose(cp.asnumpy(p1), P, atol=2e-15, rtol=0.0)
        np.testing.assert_allclose(cp.asnumpy(q1), Q, atol=2e-15, rtol=0.0)
        cp.get_default_memory_pool().free_all_blocks()

    def test_gpu_prefetch_low_memory_uses_direct_single_buffer(self):
        cp, _, _ = _cupy(free=0)
        B = np.empty((4, 2), dtype=np.uint8)
        D = {
            "cp": cp,
            "np": np,
            "B": B,
            "G_host": np.empty_like(B),
            "M": 4,
            "N": 5,
            "K": 3,
            "fixed": False,
            "B_host": None,
        }
        gpu._prepareAsyncTiles(D)
        self.assertTrue(D["B"] is B and D["B_host"] is None)
        self.assertTrue(not D.get("async_tiles", False) and "prefetch" not in D)

    def test_gpu_prefetch_cache_includes_capacity_bound_partial_tile(self):
        M, N, K, chunk = 10, 5, 3, 4
        total = 4 << 30
        reserve = gpu._optimizerBytes(M, N, K) + max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
        G = np.empty((M, 2), dtype=np.uint8)

        ### Prepare one async backend at a selected free-memory size
        def prepare(space):
            cp, _, _ = _cupy(free=reserve + space, total=total)
            cp.cuda.alloc_pinned_memory = lambda n: bytearray(n)
            cp.cuda.Stream = lambda **_kwargs: MagicMock()
            cp.cuda.Event = lambda **_kwargs: MagicMock()
            cp.empty = np.empty
            cp.empty_like = np.empty_like
            D = {
                "cp": cp,
                "np": np,
                "B": np.empty((chunk, 2), dtype=np.uint8),
                "G_host": G,
                "M": M,
                "N": N,
                "K": K,
                "chunk": chunk,
                "fixed": False,
                "B_host": None,
            }
            gpu._prepareAsyncTiles(D)
            return D

        full = prepare(G.nbytes)
        self.assertEqual(full["cache_rows"], M)
        self.assertEqual(full["G_cache"].shape, G.shape)

        prefix = prepare(G.nbytes - 1)
        self.assertEqual(prefix["cache_rows"], 2 * chunk)
        self.assertEqual(prefix["G_cache"].shape, (2 * chunk, G.shape[1]))

    def test_gpu_prefetch_late_failure_restores_single_buffer(self):
        calls = 0

        ### Fail the second free-memory query
        def memory():
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("late CUDA failure")
            return 16 << 30, 16 << 30

        cp, pool, pinned = _cupy()
        cp.cuda.runtime.memGetInfo = memory
        cp.cuda.alloc_pinned_memory = lambda n: bytearray(n)
        cp.cuda.Stream = lambda **_kwargs: MagicMock()
        cp.cuda.Event = lambda **_kwargs: MagicMock()
        cp.empty_like = np.empty_like
        B = np.empty((4, 2), dtype=np.uint8)
        D = {
            "cp": cp,
            "np": np,
            "B": B,
            "G_host": np.empty_like(B),
            "M": 4,
            "N": 5,
            "K": 3,
            "chunk": 4,
            "fixed": False,
            "B_host": None,
        }
        gpu._prepareAsyncTiles(D)
        self.assertTrue(D["B"] is B and D["B_host"] is None)
        self.assertTrue("prefetch" not in D and "async_tiles" not in D)
        pool.free_all_blocks.assert_called_once()
        pinned.free_all_blocks.assert_called_once()

    def test_gpu_streamed_likelihood_maps_share_one_tile_loop(self):
        calls = []
        tiles = ((0, 2, 2, object()), (2, 5, 3, object()))

        ### Record one streamed Q accumulation
        def q_acc(_grid, _block, args, shared_mem):
            calls.append(("q", int(args[1]), shared_mem))

        ### Record one streamed P update
        def p_map(_grid, _block, args, shared_mem):
            calls.append(("p", int(args[1]), shared_mem))

        ### Record the final streamed Q solve
        def q_solve(_grid, _block, _args):
            calls.append(("solve",))

        D = {
            "np": np,
            "M": 5,
            "N": 3,
            "block": 32,
            "q_mem": 64,
            "p_mem": 96,
            "dims": (np.int32(3),),
            "g_q": np.empty((3, 2)),
            "q_em": q_acc,
            "p_em": p_map,
            "q_em_solve": q_solve,
        }
        p, q = np.empty((5, 2)), np.empty((3, 2))
        p_out, q_out = np.empty_like(p), np.empty_like(q)
        with patch.object(gpu, "_backendTiles", return_value=iter(tiles)):
            gpu._streamedEmMap(D, p, q, p_out, q_out)
        self.assertEqual(
            calls, [("q", 2, 64), ("p", 2, 96), ("q", 3, 64), ("p", 3, 96), ("solve",)]
        )

        calls.clear()
        with patch.object(gpu, "_backendTiles", return_value=iter(tiles)):
            gpu._streamedEmQMap(D, p, q, q_out)
        self.assertEqual(calls, [("q", 2, 64), ("q", 3, 64), ("solve",)])

    def test_gpu_likelihood_sqp_finishes_q_before_updating_p(self):
        p, q = np.full((5, 2), 0.4), np.full((3, 2), 0.5)
        po, qo = np.empty_like(p), np.empty_like(q)
        tiles = ((0, 2, 2, object()), (2, 5, 3, object()))
        for stream in (False, True):
            calls = []

            ### Set Q before supervision
            def updateQ(_grid, _block, args, **_kwargs):
                calls.append("q")
                args[-1][:] = (0.3, 0.7)

            def superQ(_D, out):
                calls.append("super")
                out[0] = (0.9, 0.1)

            ### Every P tile must see the complete supervised Q
            def updateP(_grid, _block, args, **_kwargs):
                calls.append("p")
                self.assertIs(args[-2], qo)
                np.testing.assert_array_equal(qo[0], (0.9, 0.1))
                np.testing.assert_array_equal(qo[1:], np.tile((0.3, 0.7), (2, 1)))

            D = {
                "np": np,
                "M": 5,
                "N": 3,
                "block": 32,
                "sqp_mem": 64,
                "stats_mem": 64,
                "G": object(),
                "dims": (np.int32(3),) if stream else (np.int32(5), np.int32(3)),
                "V": object(),
                "p_sqp": updateP,
                "p_map": updateP,
                "q_sqp": updateQ,
                "q_acc": lambda *_args, **_kwargs: calls.append("acc"),
                "q_solve": updateQ,
                "g_q": np.empty_like(q),
                "H_q": np.empty((3, 3)),
            }
            with (
                patch.object(gpu, "_superQ", side_effect=superQ),
                patch.object(gpu, "_backendTiles", side_effect=lambda *_args, **_kw: iter(tiles)),
            ):
                if stream:
                    gpu._streamedMap(D, p, q, po, qo)
                else:
                    gpu._residentMap(D, p, q, po, qo)
            ref = ["acc", "acc", "q", "super", "p", "p"] if stream else ["q", "super", "p"]
            self.assertEqual(calls, ref)

    def test_gpu_sqp_tie_returns_control_to_the_optimizer(self):
        p = np.full((1, 2), 0.4)
        q = np.full((1, 2), 0.5)
        p1, p2 = np.empty_like(p), np.empty_like(p)
        q1, q2 = np.empty_like(q), np.empty_like(q)

        ### Reproduce the accepted state as a tied proposal
        def step(_D, p0, q0, po, qo):
            po[:] = p0
            qo[:] = q0

        D = {"cp": np, "sqp": step, "likelihood": lambda *_args: 10.0}
        with (
            patch.object(gpu, "_auxKernels", new=cudaAux),
            patch.object(gpu, "_gpuEmProposal", return_value=(11.0, False)) as fallback,
        ):
            out = gpu._likelihoodBacktrackProposal(D, p, q, p1, p2, q1, q2, 10.0, False)
        self.assertEqual(out, (10.0, False))
        fallback.assert_not_called()

    def test_gpu_zal_tie_scores_base_map(self):
        p = np.full((1, 2), 0.4)
        q = np.full((1, 2), 0.5)
        p1, p2 = np.empty_like(p), np.empty_like(p)
        q1, q2 = np.empty_like(q), np.empty_like(q)
        scores = iter((10.0, 11.0))
        D = {
            "map": lambda _D, _p, _q, po, qo, _mixed: (po.fill(0.4), qo.fill(0.5)),
            "likelihood": lambda *_args: next(scores),
        }
        Z = {"n": 0}
        with (
            patch.object(gpu, "_zalExtrapolate", return_value=True),
            patch.object(functions, "zalRestart") as restart,
        ):
            out = gpu._sqpProposal(np, D, p, q, p1, p2, q1, q2, Z, 10.0, False)
        self.assertEqual(out, (11.0, False))
        restart.assert_called_once_with(Z)

    def test_gpu_likelihood_qn_tie_scores_base_map(self):
        p = np.full((1, 2), 0.4)
        q = np.full((1, 2), 0.5)
        p1, p2 = np.empty_like(p), np.empty_like(p)
        q1, q2 = np.empty_like(q), np.empty_like(q)
        scores = iter((10.0, 11.0))
        D = {
            "cp": np,
            "map": lambda _D, _p, _q, po, qo: (po.fill(0.4), qo.fill(0.5)),
            "likelihood": lambda *_args: next(scores),
        }
        with patch.object(gpu, "_qn"):
            out = gpu._gpuEmProposal(D, p, q, p1, p2, q1, q2, 10.0, False)
        self.assertEqual(out, (11.0, False))

    def test_gpu_cpu_em_fallback_zeros_statistics(self):
        class Array:
            ### Copy one host array into the fake device wrapper
            def __init__(self, x):
                self.x = np.array(x, copy=True)

            ### Replace the fake device values from one host array
            def set(self, x):
                self.x[:] = x

        cp = SimpleNamespace(asnumpy=lambda x: x.x.copy())
        p = Array(np.full((2, 2), 0.4))
        q = Array(np.full((3, 2), 0.5))
        p1, p2 = Array(p.x), Array(p.x)
        q1, q2 = Array(q.x), Array(q.x)

        ### Verify and replace the cleared scalar-EM state
        def quasi(_G, P0, Q0, T, _P1, P2, _Q1, Q2, _y):
            self.assertEqual(np.count_nonzero(T), 0)
            P0[:] = 0.45
            Q0[:] = 0.5
            P2[:] = 0.5
            Q2[:] = 0.5

        D = {"cp": cp, "np": np, "likelihood": lambda _D, px, _qx: float(px.x.sum())}
        with patch("fastmixture2.functions.quasi", side_effect=quasi):
            out = gpu._cpuEmProposal(D, object(), p.x, p, q, p1, p2, q1, q2, 0.0, None)
        self.assertTrue(out[0] == float(p1.x.sum()) and out[1] is True)

    def test_gpu_run_cleanup_is_exception_safe(self):
        G, P, Q, q_nrm = _state()
        cp, pool, pinned = _cupy()
        run = {"iter": 1, "tole": 0.0, "check": 1}
        workers = []

        def failed(_cp, _np, _G, _P, _Q, _nrm, _y, opt, _L0, _fixed):
            workers.append(opt["_copy_pool"])
            workers[-1].submit(lambda: None).result()
            raise RuntimeError("failed")

        with (
            patch.dict(os.environ, OMP_NUM_THREADS="2"),
            patch.object(gpu, "_loadCupy", return_value=cp),
            patch.object(gpu, "_sqpRun", side_effect=failed),
            self.assertRaisesRegex(RuntimeError, "failed"),
        ):
            gpu.sqpRun(G, P, Q, q_nrm, None, run)
        pool.free_all_blocks.assert_called_once()
        pinned.free_all_blocks.assert_called_once()
        cp.cuda.runtime.deviceSynchronize.assert_called_once()
        self.assertNotIn("_copy_pool", run)
        with self.assertRaisesRegex(RuntimeError, "shutdown"):
            workers[0].submit(lambda: None)


if __name__ == "__main__":
    unittest.main()
