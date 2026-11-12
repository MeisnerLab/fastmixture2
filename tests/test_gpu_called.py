"""Regression tests for called-genotype GPU planning."""

__author__ = "Jonas Meisner"

import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import (
    _unpack,
    assertValid,
    cudaAux,
    cudaEmpty,
    loadCupy,
    makeFixture,
    makeLikelihoodFixture,
    packGenotypes,
    writePlink,
)

from fastmixture2 import defaults, functions, gpu, kernels, shared, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.kernels import isFoldMasked, maskFold, packedGenotypes
from fastmixture2.main import buildParser

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check GPU planning with CPU test doubles
class GpuCalledTest(unittest.TestCase):
    def test_shared_scores_preserve_native_routes_and_reuse_symbols(self):
        for K, N, gl in ((5, 4099, False), (16, 73, False), (16, 4099, False), (16, 4099, True)):
            base, tiled = MagicMock(), MagicMock()
            block = gpu._kernelConfiguration(K)[0]
            D = {
                "cp": object(),
                "np": np,
                "K": K,
                "N": N,
                "L": (N + 3) // 4,
                "gl": gl,
                "block": block,
                "like_mem": block * 8,
                "like": base,
            }
            P, Q, out = np.empty((7, K)), np.empty((N, K)), np.empty(7)
            with (
                self.subTest(K=K, N=N, gl=gl),
                patch.object(
                    gpu, "_compileKernels", return_value=({"packed_loglike_shared": tiled}, 0.0)
                ) as compile,
            ):
                for _ in range(2):
                    gpu._scoreTile(D, None, P, Q, out)
                shared = K == 16 and N >= 1024 and not gl
                self.assertEqual(compile.call_count, int(shared))
                self.assertEqual(tiled.call_count, 2 if shared else 0)
                self.assertEqual(base.call_count, 0 if shared else 2)
                fn = tiled if shared else base
                self.assertEqual(fn.call_args.args[0], (2,) if shared else (7,))
                self.assertEqual(fn.call_args.args[1], (block * (4 if shared else 1),))

    def test_gpu_small_resident_blas_dispatch_depends_only_on_k_and_precision(self):
        cp = SimpleNamespace(
            asarray=np.asarray,
            empty=cudaEmpty,
            empty_like=np.empty_like,
            float32=np.float32,
            float64=np.float64,
            cuda=SimpleNamespace(runtime=SimpleNamespace(deviceSynchronize=lambda: None)),
        )
        G = packGenotypes(np.zeros((23, 11), dtype=np.uint8))

        def compileKernels(_cp, _K, _block, names, **_kwargs):
            return {name: MagicMock() for name in names}, 0.0

        for K in range(2, 17):
            p, q = np.full((23, K), 0.4), np.full((11, K), 1 / K)
            for mixed in (False, True):
                for fixed in (False, True):
                    with (
                        self.subTest(K=K, mixed=mixed, fixed=fixed),
                        patch.object(gpu, "_compileKernels", side_effect=compileKernels),
                    ):
                        D = gpu._residentBackend(cp, np, G, p, q, mixed=mixed, fixed=fixed)
                    self.assertEqual(D["blas"] is not None, mixed and K >= 4)
                    self.assertEqual(D["q_sqp32"] is not None, mixed and K < 4)
                    self.assertEqual(D["p_sqp"] is None, fixed)
                    if D["blas"] is not None:
                        self.assertEqual(D["blas"]["solve_p"] is None, fixed)
                        self.assertEqual(D["blas"]["solve"] is not None, K >= 8)

    def test_gpu_blas_workspace_is_bounded(self):
        for M, N, K, m in (
            (37_567, 73, 4, 8192),
            (37_567, 73, 16, 8192),
            (20_000, 256, 16, 8192),
            (20_000, 257, 16, 8064),
            (20_000, 330, 4, 6272),
            (20_000, 512, 16, 4096),
            (20_000, 1024, 16, 2048),
            (1_000_000, 2504, 5, 2048),
            (1_000_000, 31_500, 5, 1920),
            (1_000_000, 63_000, 10, 1792),
            (1_000_000, 500_000, 16, 1664),
        ):
            with self.subTest(M=M, N=N, K=K):
                D = {
                    "cp": np,
                    "np": np,
                    "M": M,
                    "N": N,
                    "K": K,
                    "P": np.empty((M, K)),
                    "Q": np.empty((N, K)),
                }
                kern = {
                    name: None
                    for name in (
                        "add_stats32",
                        "packed_weights32",
                        "outer32",
                        "solve_q_statistics",
                        "accumulate_q_packed",
                    )
                }
                W = gpu._blasWorkspace(D, kern)
                size = sum(W[k].nbytes for k in ("s", "w", "z", "t", "g64", "h64"))
                self.assertLessEqual(size, defaults.SQP_BLAS_WORKSPACE_BYTES)
                self.assertEqual(W["m"], m)
                self.assertLessEqual(W["n"], min(N, 4096))
                self.assertEqual(W["p"].nbytes + W["q"].nbytes, 4 * K * (M + N))

    def test_gpu_small_panel_memory_accounts_for_blas_mirrors(self):
        M, N = 23, 11
        G = packGenotypes(np.zeros((M, N), dtype=np.uint8))
        total = 16 << 30
        reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
        for K in (3, 4, 5, 16):
            p, q = np.full((M, K), 0.4), np.full((N, K), 1 / K)
            for fixed in (False, True):
                for it in (2, 10):
                    size = G["data"].nbytes + 8 * (p.size + q.size)
                    size += gpu._optimizerBytes(M, N, K, fixed) + 8 * M + (64 << 20)
                    if K >= 4 and it > defaults.GPU_SQP_EXACT_POLISH_ITERATIONS:
                        size += 4 * (p.size + q.size)
                    for free in (size + reserve, size + reserve - 1):
                        cp = SimpleNamespace(
                            cuda=SimpleNamespace(
                                runtime=SimpleNamespace(memGetInfo=lambda: (free, total))
                            ),
                            get_default_memory_pool=lambda: SimpleNamespace(
                                free_all_blocks=lambda: None
                            ),
                        )
                        with (
                            self.subTest(K=K, fixed=fixed, it=it, free=free),
                            patch.object(gpu, "_residentBackend", return_value="resident"),
                            patch.object(gpu, "_streamedBackend", return_value="streamed"),
                            patch.object(gpu, "_prepareOptimizer", side_effect=lambda D, *_args: D),
                        ):
                            mode = gpu._selectBackend(cp, np, G, p, q, {"iter": it}, fixed=fixed)
                        self.assertEqual(mode, "resident" if free == size + reserve else "streamed")

    def test_nonfinite_em_confirmation_preserves_accepted_device_state(self):
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                p, q = P.copy(), Q.copy()
                D = {"cp": np, "np": np, "P": p, "Q": q, "M": M, "N": N, "K": K, "mode": "streamed"}
                gpu._prepareOptimizer(D, None, fixed)

                def proposal(cp, d, p, q, p1, p2, q1, q2, *args):
                    if not fixed:
                        p1[:] = 0.45
                    q1[:] = 1.0 / K
                    return -99.999, True

                with (
                    patch.object(gpu, "_selectBackend", return_value=D),
                    patch.object(gpu, "_cudaInfo"),
                    patch.object(gpu, "_sqpProposal", side_effect=proposal),
                    patch.object(gpu, "_emProposal", return_value=(np.nan, True)),
                    patch.object(gpu, "_finishCuda") as finish,
                ):
                    gpu._sqpRun(
                        np,
                        np,
                        packGenotypes(G),
                        P,
                        Q,
                        np.full(N, 2.0 * M),
                        None,
                        {"iter": 2, "off": 1, "tole": 1.0, "check": 10, "quiet": True},
                        -100.0,
                        fixed,
                    )
                args = finish.call_args.args
                np.testing.assert_array_equal(args[3], P if fixed else 0.45)
                np.testing.assert_array_equal(args[4], 1.0 / K)
                self.assertEqual(args[5:9], (-99.999, 2, False, "numerical failure"))
                np.testing.assert_array_equal(p, P)
                np.testing.assert_array_equal(q, Q)

    def test_gpu_auto_backend_respects_device_memory_budget(self):
        ### Emulate the required CuPy memory surface
        def cupy(free, total):
            runtime = SimpleNamespace(memGetInfo=lambda: (free, total))
            pool = SimpleNamespace(free_all_blocks=MagicMock())
            return SimpleNamespace(
                cuda=SimpleNamespace(runtime=runtime), get_default_memory_pool=lambda: pool
            )

        geno = packGenotypes(G)
        total = 16 << 30
        with (
            patch.object(gpu, "_residentBackend", return_value="resident") as resident,
            patch.object(gpu, "_streamedBackend", return_value="streamed") as streamed,
            patch.object(gpu, "_prepareOptimizer", side_effect=lambda D, *_args: D),
        ):
            selected = gpu._selectBackend(cupy(total, total), np, geno, P, Q, {})
            self.assertEqual(selected, "resident")
            resident.assert_called_once()
            streamed.assert_not_called()

            selected = gpu._selectBackend(cupy(512 << 20, total), np, geno, P, Q, {})
            self.assertEqual(selected, "streamed")
            streamed.assert_called_once()

    def test_gpu_optimizer_storage_accounts_for_mode_and_fixed_p(self):
        M, N, K = 1_000, 200, 8
        joint = (M + N) * K
        fixed = N * K
        called = 16 + 8 * defaults.ZAL_DEPTH
        self.assertEqual(gpu._optimizerBytes(M, N, K), called * joint)
        self.assertEqual(gpu._optimizerBytes(M, N, K, fixed=True), called * fixed)
        for k in (7, 8, 9, 10):
            block, shared_mem, _ = gpu._kernelConfiguration(k)
            stats = k + k * (k + 1) // 2
            width = block // 32 if k == 8 or k >= 10 else block
            self.assertEqual(shared_mem, stats * width * 8)

    def test_gpu_optimizer_memory_matches_allocated_history_for_both_inputs(self):
        for gl in (False, True):
            for fixed in (False, True):
                D = {"cp": np, "P": P, "Q": Q, "gl": gl}
                gpu._prepareOptimizer(D, None, fixed)
                size = sum(D[k].nbytes for k in ("p1", "p2", "q1", "q2") if D[k] is not None)
                size += sum(D["Z"][k].nbytes for k in ("up", "vp", "uq", "vq"))
                self.assertEqual(size, gpu._optimizerBytes(M, N, K, fixed))

    def test_gpu_resident_oom_falls_back_to_streaming(self):
        sync = MagicMock()
        runtime = SimpleNamespace(memGetInfo=lambda: (16 << 30, 16 << 30), deviceSynchronize=sync)
        pool = SimpleNamespace(free_all_blocks=MagicMock())
        cp = SimpleNamespace(
            cuda=SimpleNamespace(
                runtime=runtime, memory=SimpleNamespace(OutOfMemoryError=MemoryError)
            ),
            get_default_memory_pool=lambda: pool,
        )
        geno = packGenotypes(G)
        with (
            patch.object(gpu, "_residentBackend", side_effect=MemoryError) as resident,
            patch.object(gpu, "_streamedBackend", return_value="streamed") as streamed,
            patch.object(gpu, "_prepareOptimizer", side_effect=lambda D, *_args: D),
        ):
            selected = gpu._selectBackend(cp, np, geno, P, Q, {"iter": 10})
        self.assertEqual(selected, "streamed")
        resident.assert_called_once()
        streamed.assert_called_once()
        sync.assert_called_once()
        self.assertEqual(pool.free_all_blocks.call_count, 2)

    def test_gpu_fixed_backend_compiles_only_q_statistics(self):
        cuda = SimpleNamespace(runtime=SimpleNamespace(deviceSynchronize=lambda: None))
        cp = SimpleNamespace(asarray=np.asarray, empty=cudaEmpty, float64=np.float64, cuda=cuda)
        requested = []

        ### Record one requested called-genotype kernel set
        def compileKernels(_cp, _K, _block, names, **_kwargs):
            requested.extend(names)
            return {name: MagicMock() for name in names}, 0.0

        with patch.object(gpu, "_compileKernels", side_effect=compileKernels):
            D = gpu._residentBackend(cp, np, packGenotypes(G), P, Q, mixed=True, fixed=True)
        self.assertIn("update_q_packed", requested)
        self.assertIn("update_q_packed_fp32", requested)
        self.assertNotIn("update_p_packed", requested)
        self.assertNotIn("update_p_packed_fp32", requested)
        self.assertTrue(D["map"] is None and D["p_sqp"] is None and (D["p_sqp32"] is None))

    def test_gpu_kernel_compilation_omits_name_expressions(self):
        calls = {}

        ### Record one requested kernel symbol
        def getFunction(name):
            calls.setdefault("names", []).append(name)
            return name

        ### Record RawModule options without an object wrapper
        def rawModule(**kwargs):
            calls["builds"] = calls.get("builds", 0) + 1
            calls.update(kwargs)
            return SimpleNamespace(get_function=getFunction)

        cp = SimpleNamespace(
            RawModule=rawModule, cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0))
        )
        names = ("update_q_packed", "packed_loglike")
        kern, _ = gpu._compileKernels(cp, 3, 128, names)
        gpu._compileKernels(cp, 3, 128, names)
        self.assertNotIn("name_expressions", calls)
        self.assertEqual(calls["builds"], 1)
        self.assertEqual(calls["names"], 2 * list(names))
        self.assertEqual(tuple(kern), names)

    def test_gpu_setup_reuses_main_and_fusion_modules(self):
        cp = SimpleNamespace(
            RawModule=MagicMock(return_value=SimpleNamespace(get_function=lambda name: name)),
            cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)),
        )
        names = ("update_q_packed", "packed_loglike")
        with (
            patch.dict(gpu._CUDA_MODULES, {}, clear=True),
            patch.dict(gpu._AUX_KERNELS, {}, clear=True),
        ):
            for _ in range(2):
                kern, sec = gpu._compileKernels(cp, 3, 128, names, aux=True)
                self.assertEqual(tuple(kern), names)
                self.assertGreaterEqual(sec, 0.0)
            self.assertEqual(cp.RawModule.call_count, 2)
            self.assertNotIn("name_expressions", cp.RawModule.call_args_list[0].kwargs)
            self.assertIn("name_expressions", cp.RawModule.call_args_list[1].kwargs)

    def test_gpu_supervision_precedes_called_p_update(self):
        y = np.array([1, 0, 3, 2], dtype=np.uint8)
        q = Q[:4].copy()
        q_out = np.empty_like(q)
        p = P[:5].copy()
        p_out = np.empty_like(p)
        seen = []

        ### Form one unconstrained device Q proposal
        def qMap(_grid, _block, args, shared_mem):
            args[-1][:] = 1.0 / K
            self.assertGreaterEqual(shared_mem, 1)

        ### Inspect the Q rows consumed by the device P proposal
        def pMap(_grid, _block, args, shared_mem):
            seen.append(args[-2].copy())
            args[-1][:] = args[-3]
            self.assertGreaterEqual(shared_mem, 1)

        D = {
            "np": np,
            "cp": np,
            "K": K,
            "N": q.shape[0],
            "M": p.shape[0],
            "block": 32,
            "sqp_mem": 256,
            "q_sqp": qMap,
            "q_sqp32": None,
            "p_sqp": pMap,
            "p_sqp32": None,
            "G": np.empty((1, 1), dtype=np.uint8),
            "dims": (p.shape[0], q.shape[0], 1),
            "V": np.eye(K),
        }
        gpu._prepareSupervision(D, y)
        with patch.object(gpu, "_auxKernels", new=cudaAux):
            gpu._residentMap(D, p, q, p_out, q_out)
        expected = np.random.default_rng(12).random(q.shape)
        kernels.initQ(expected, y)
        np.testing.assert_array_equal(seen[0][y > 0], expected[y > 0])
        np.testing.assert_array_equal(q_out[y > 0], expected[y > 0])

    def test_gpu_streamed_q_map_restores_supervision(self):
        y = np.array([1, 0, 3, 2], dtype=np.uint8)
        q = Q[:4].copy()
        q_out = np.empty_like(q)
        p = P[:5].copy()

        ### Leave controlled accumulated statistics unchanged
        def accumulate(_grid, _block, _args, shared_mem):
            self.assertGreaterEqual(shared_mem, 1)

        ### Form one unconstrained streamed Q proposal
        def solve(_grid, _block, args):
            args[-1][:] = 1.0 / K

        D = {
            "np": np,
            "cp": np,
            "K": K,
            "N": q.shape[0],
            "L": 1,
            "dims": (np.int32(q.shape[0]), np.int32(1)),
            "block": 32,
            "stats_mem": 256,
            "q_acc": accumulate,
            "q_solve": solve,
            "g_q": np.empty_like(q),
            "H_q": np.empty((q.shape[0], K * (K + 1) // 2)),
            "V": np.eye(K),
        }
        gpu._prepareSupervision(D, y)
        tiles = ((0, p.shape[0], p.shape[0], np.empty((p.shape[0], 1), dtype=np.uint8)),)
        with (
            patch.object(gpu, "_auxKernels", new=cudaAux),
            patch.object(gpu, "_backendTiles", return_value=iter(tiles)),
        ):
            gpu._streamedQMap(D, p, q, q_out)
        expected = np.random.default_rng(12).random(q.shape)
        kernels.initQ(expected, y)
        np.testing.assert_array_equal(q_out[y > 0], expected[y > 0])

    def test_gpu_called_projection_uses_only_q_maps(self):
        p = P[:10].copy()
        q = Q[:8].copy()
        q1, q2 = np.empty_like(q), np.empty_like(q)
        calls = []

        ### Form one controlled fixed-P Q map
        def qMap(D, p0, q0, out, mixed):
            self.assertIs(p0, p)
            out[:] = q0
            calls.append(mixed)
            gpu._superQ(D, out)

        D = {
            "map_q": qMap,
            "map": MagicMock(side_effect=AssertionError("Projection updated P")),
            "likelihood": lambda _D, p0, _q: 11.0 if p0 is p else -1.0,
        }
        Z = {"up": np.empty((1, 0, K)), "n": 0, "i": 0}
        with patch.object(gpu, "_zalExtrapolate", return_value=False):
            L, first = gpu._sqpProposal(np, D, p, q, None, None, q1, q2, Z, 10.0, False, fixed=True)
        self.assertEqual(L, 11.0)
        self.assertIs(first, False)
        self.assertEqual(calls, [False, False])
        D["map"].assert_not_called()

    def test_gpu_streaming_tile_iterator_preserves_rows(self):
        ### Make one sliceable fake device buffer
        def device(shape):
            B = MagicMock()
            B.data = np.empty(shape, dtype=np.float32)

            ### Make one writable device view
            def view(key):
                X = MagicMock()
                X.data = B.data[key]
                X.shape = X.data.shape
                X.set.side_effect = lambda data: np.copyto(X.data, data)
                return X

            B.__getitem__.side_effect = view
            return B

        G = np.arange(42, dtype=np.float32).reshape(7, 3, 2)
        B = device((3, 3, 2))
        rows = []
        bounds = []
        for b, e, m, X in gpu._deviceTiles(B, G, 3):
            bounds.append((b, e, m))
            rows.append(X.data.copy())
        self.assertEqual(bounds, [(0, 3, 3), (3, 6, 3), (6, 7, 1)])
        np.testing.assert_array_equal(np.concatenate(rows), G)

    def test_gpu_streaming_tile_cache_reuses_complete_prefix(self):
        cache = np.arange(18).reshape(6, 3)
        tail = np.arange(18, 30).reshape(4, 3)
        D = {
            "async_tiles": True,
            "cache_rows": 6,
            "cache_ready": True,
            "chunk": 3,
            "G_cache": cache,
        }

        ### Emulate the uncached suffix iterator
        def tiles(_, start=0, fill_cache=False):
            self.assertEqual(start, 6)
            self.assertFalse(fill_cache)
            yield 6, 10, 4, tail

        with patch.object(gpu, "_asyncDeviceTiles", side_effect=tiles):
            rows = list(gpu._backendTiles(D))
        self.assertEqual([x[:3] for x in rows], [(0, 3, 3), (3, 6, 3), (6, 10, 4)])
        np.testing.assert_array_equal(
            np.concatenate([x[3] for x in rows]), np.arange(30).reshape(10, 3)
        )

        D["cache_ready"] = False

        ### Mark the cache ready only after one complete fill pass
        def fill(_, start=0, fill_cache=False):
            self.assertEqual(start, 0)
            self.assertTrue(fill_cache)
            yield 0, 3, 3, cache[:3]

        with patch.object(gpu, "_asyncDeviceTiles", side_effect=fill):
            list(gpu._backendTiles(D))
        self.assertTrue(D["cache_ready"])

    def test_gpu_host_copies_respect_the_requested_threads(self):
        class Buffer:
            def __init__(self, data):
                self.data = data

            def __getitem__(self, key):
                return Buffer(self.data[key])

            def set(self, data, stream=None):
                np.copyto(self.data, data)

        for n in (1, 2, 16):
            seen, lock = set(), threading.Lock()
            completed, failed = set(), False
            active, peak = 0, 0
            blocked = None
            hold, started = threading.Event(), threading.Event()

            def copy(out, data):
                nonlocal active, peak
                with lock:
                    seen.add(threading.get_ident())
                    active += 1
                    peak = max(peak, active)
                try:
                    if data[0, 0] == blocked:
                        started.set()
                        hold.wait()
                    if failed and data[0, 0] == 51:
                        raise RuntimeError("copy failed")
                    np.copyto(out, data)
                finally:
                    with lock:
                        active -= 1
                        completed.add(int(data[0, 0]))

            G = np.arange(111).reshape(37, 3)
            D = {
                "cp": SimpleNamespace(cuda=SimpleNamespace(get_current_stream=MagicMock)),
                "np": SimpleNamespace(copyto=copy),
                "G_host": G,
                "M": 37,
                "chunk": 17,
                "B": tuple(Buffer(np.empty((17, 3), G.dtype)) for _ in range(2)),
                "B_host": tuple(np.empty((17, 3), G.dtype) for _ in range(2)),
                "copy_stream": MagicMock(),
                "copy_done": (MagicMock(), MagicMock()),
                "compute_done": (MagicMock(), MagicMock()),
                "tile_copied": [False, False],
                "tile_used": [False, False],
            }
            with patch.dict(os.environ, OMP_NUM_THREADS=str(n)):
                with patch.object(gpu, "ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool:
                    rows = [X.data.copy() for _, _, _, X in gpu._asyncDeviceTiles(D)]
            self.assertEqual(pool.call_count, int(n > 1))
            if n > 1:
                pool.assert_called_once_with(max_workers=n - 1)
            self.assertLessEqual(len(seen), n)
            self.assertLessEqual(peak, max(1, n - 1))
            self.assertEqual(active, 0)
            if n < 3:
                self.assertEqual(len(seen), n)
            np.testing.assert_array_equal(np.concatenate(rows), G)
            if n > 1:
                with (
                    patch.dict(os.environ, OMP_NUM_THREADS=str(n)),
                    ThreadPoolExecutor(max_workers=n - 1) as workers,
                ):
                    D["copy_pool"] = workers
                    with patch.object(gpu, "ThreadPoolExecutor") as create:
                        for _ in range(2):
                            rows = [X.data.copy() for _, _, _, X in gpu._asyncDeviceTiles(D)]
                            np.testing.assert_array_equal(np.concatenate(rows), G)
                    create.assert_not_called()
                    if n == 16:
                        for close in (True, False):
                            blocked, failed = (51, False) if close else (57, True)
                            hold.clear()
                            started.clear()
                            ended, errors = threading.Event(), []
                            tiles = gpu._asyncDeviceTiles(D)
                            before = D["compute_done"][0].record.call_count
                            thread = None

                            def finish():
                                try:
                                    if close:
                                        tiles.close()
                                    else:
                                        next(tiles)
                                except Exception as err:
                                    errors.append(err)
                                finally:
                                    ended.set()

                            try:
                                next(tiles)
                                self.assertTrue(started.wait(5))
                                thread = threading.Thread(target=finish, daemon=True)
                                thread.start()
                                self.assertFalse(ended.wait(0.05))
                            finally:
                                hold.set()
                                if thread is not None:
                                    thread.join(5)
                                blocked, failed = None, False
                            self.assertFalse(thread.is_alive())
                            self.assertEqual(active, 0)
                            self.assertEqual(len(errors), int(not close))
                            if errors:
                                self.assertRegex(str(errors[0]), "copy failed")
                            self.assertEqual(D["compute_done"][0].record.call_count, before + 1)
                            self.assertTrue(D["tile_used"][0])
                            rows = [X.data.copy() for _, _, _, X in gpu._asyncDeviceTiles(D)]
                            np.testing.assert_array_equal(np.concatenate(rows), G)
                    self.assertEqual(workers.submit(lambda: 1).result(), 1)
                D.pop("copy_pool")
            if n == 16:
                completed.clear()
                failed = True
                with (
                    patch.dict(os.environ, OMP_NUM_THREADS=str(n)),
                    self.assertRaisesRegex(RuntimeError, "copy failed"),
                ):
                    list(gpu._asyncDeviceTiles(D))
                self.assertEqual(active, 0)
                self.assertEqual(completed, {0, *range(51, 102, 6)})

    def test_gpu_streaming_tile_cache_reuses_final_partial_tile(self):
        cache = np.arange(30).reshape(10, 3)
        D = {
            "async_tiles": True,
            "cache_rows": 10,
            "cache_ready": True,
            "chunk": 4,
            "G_cache": cache,
        }

        ### Emulate the empty uncached suffix at the exact marker count
        def tiles(_, start=0, fill_cache=False):
            self.assertEqual(start, 10)
            self.assertFalse(fill_cache)
            yield from ()

        with patch.object(gpu, "_asyncDeviceTiles", side_effect=tiles):
            rows = list(gpu._backendTiles(D))
        self.assertEqual([x[:3] for x in rows], [(0, 4, 4), (4, 8, 4), (8, 10, 2)])
        np.testing.assert_array_equal(np.concatenate([x[3] for x in rows]), cache)

    def test_gpu_fold_mask_uses_global_entry_coordinates(self):
        mask = MagicMock()
        B = MagicMock()
        D = {
            "fold_mask": mask,
            "fold": 2,
            "folds": 5,
            "fold_seed": 987654321,
            "N": 31,
            "L": 8,
            "np": np,
        }
        gpu._maskFoldTile(D, 47, 13, B)
        grid, block, args = mask.call_args.args
        self.assertEqual(grid, (1,))
        self.assertEqual(block, (256,))
        self.assertIs(args[0], B)
        self.assertEqual(tuple((int(x) for x in args[1:])), (13, 31, 8, 47, 2, 5, 987654321))

    def test_gpu_fold_counts_accumulate_training_observations(self):
        geno = G[:13, :11].copy()
        geno[::4, ::3] = 9
        packed = packGenotypes(geno)
        rows = ((0, 5, 5, packed["data"][:5]), (5, 13, 8, packed["data"][5:]))
        out = np.empty(11)

        ### Emulate the CUDA tile counter with the native packed counter
        def count(_grid, _block, args, shared_mem):
            B, _M, N, _L, dst = args
            tmp = np.empty(int(N))
            shared.countPackedRows(B, tmp, int(N))
            dst += tmp
            self.assertGreaterEqual(shared_mem, 32)

        D = {
            "mode": "streamed",
            "train_nrm": out,
            "fold_count": count,
            "N": 11,
            "L": packed["data"].shape[1],
            "block": 32,
            "like_mem": 256,
            "np": np,
        }
        expected = np.empty(11)
        shared.countPackedRows(packed["data"], expected, 11)
        with patch.object(gpu, "_backendTiles", return_value=iter(rows)):
            np.testing.assert_array_equal(gpu._foldCounts(D), expected)

    def test_hybrid_gpu_dispatches_directly_without_cpu_em(self):
        geno = packGenotypes(G)
        p = P.copy()
        q = Q.copy()
        q_nrm = np.full(N, 2.0 * M)
        expected = {"like": -123.0, "iter": 2, "conv": True}
        run = {"iter": 2, "tole": 1e-9, "check": 5, "gpu": True}
        with (
            patch.object(
                functions, "quasi", side_effect=AssertionError("GPU path entered CPU EM")
            ) as em,
            patch.object(gpu, "sqpRun", return_value=expected) as mocked,
        ):
            res = functions.hybridRun(geno, p, q, q_nrm, None, run)
        self.assertIs(res, expected)
        em.assert_not_called()
        mocked.assert_called_once()
        called = mocked.call_args.args
        self.assertIs(called[0], geno)
        self.assertIs(called[1], p)
        self.assertIs(called[2], q)
        self.assertIs(called[3], q_nrm)
        self.assertIs(called[4], None)

    def test_hybrid_gpu_dispatches_supervision_and_projection(self):
        geno = packGenotypes(G)
        q_nrm = np.full(N, 2.0 * M)
        y = np.resize(np.arange(1, K + 1, dtype=np.uint8), N)
        run = {"iter": 2, "tole": 1e-9, "check": 1, "gpu": True}
        expected = {"like": -1.0, "iter": 2, "conv": True}
        with patch.object(gpu, "sqpRun", return_value=expected) as mocked:
            res = functions.hybridRun(geno, P.copy(), Q.copy(), q_nrm, y, run)
            self.assertIs(res, expected)
            self.assertIs(mocked.call_args.args[4], y)
            self.assertIs(mocked.call_args.kwargs["fixed"], False)

            res = functions.hybridRun(geno, P.copy(), Q.copy(), q_nrm, None, run, fixed=True)
            self.assertIs(res, expected)
            self.assertIs(mocked.call_args.args[4], None)
            self.assertIs(mocked.call_args.kwargs["fixed"], True)

    def test_entry_cv_dispatches_fold_aware_starts_to_gpu_fits(self):
        geno = G.copy()
        geno[::23, ::11] = 9
        packed = packGenotypes(geno)
        mapped = packedGenotypes(packed["data"], packed["samples"], mapped=True)
        seen = []
        starts = []

        ### Supply one isolated fold-aware CPU start
        def initialize(X, k, _rng, strict=True, run=None):
            self.assertTrue(callable(run["log"]))
            self.assertTrue(isFoldMasked(X))
            self.assertEqual(k, K)
            self.assertIs(strict, False)
            starts.append(X["fold"])
            return P.copy(), Q.copy()

        ### Inspect one independently initialized masked CUDA fold
        def fit(X, P0, Q0, q_nrm, y, run, L0=None, fixed=False):
            self.assertTrue(isFoldMasked(X))
            self.assertIs(y, None)
            self.assertIs(L0, None)
            self.assertIs(fixed, False)
            self.assertTrue(run["gpu"])
            self.assertTrue(np.all(q_nrm > 0.0))
            seen.append((X["fold"], P0, Q0))
            return {
                "like": kernels.loglikeMissing(X, P0, Q0),
                "iter": 0,
                "conv": True,
                "cv_dev": 1.0,
                "cv_count": 2,
            }

        with (
            patch.object(utils, "initializeUnsupervised", side_effect=initialize),
            patch.object(gpu, "sqpRun", side_effect=fit),
            patch.object(
                kernels, "devianceFold", side_effect=AssertionError("GPU CV scored on CPU")
            ),
        ):
            res = app.cvRun(
                mapped,
                None,
                None,
                np.full(geno.shape[1], 2.0 * geno.shape[0]),
                K,
                np.random.default_rng(89),
                {"iter": 2, "tole": 0.0, "check": 10, "cv": 3, "gpu": True},
            )
        self.assertEqual(starts, [0, 1, 2])
        self.assertEqual([x[0] for x in seen], [0, 1, 2])
        self.assertEqual(len({id(x[1]) for x in seen}), 3)
        self.assertEqual(len({id(x[2]) for x in seen}), 3)
        self.assertEqual(res["avg"], 0.5)

    def test_cli_accepts_all_called_gpu_modes(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            prefix = root / "panel"
            for ext in ("bed", "bim", "fam"):
                prefix.with_suffix(f".{ext}").touch()
            pth = root / "reference.P"
            yth = root / "labels.txt"
            pth.touch()
            yth.touch()
            for option in (("--projection", str(pth)), ("--supervised", str(yth))):
                args = parser.parse_args(["--bfile", str(prefix), "-k", "3", "--gpu", *option])
                app._validateArgs(args)


### Compare called-genotype CUDA and CPU results
class CudaCalledTest(unittest.TestCase):
    def test_shared_scores_preserve_resident_and_streamed_cv_rows(self):
        cp = loadCupy()
        M, N, K = 67, 1099, 16
        rng = np.random.default_rng(31951)
        x = rng.integers(0, 3, (M, N), dtype=np.uint8)
        x[2::13], x[:, 7] = 9, 9
        G = kernels.foldView(packGenotypes(x), 1, 3, 31951)
        P = rng.uniform(0.1, 0.9, (M, K))
        Q = rng.dirichlet(np.ones(K), N)
        ref = kernels.loglikeMissing(G, P, Q)
        for mode in ("resident", "streamed"):
            if mode == "resident":
                D = gpu._residentBackend(cp, np, G, P, Q)
            else:
                D = gpu._streamedBackend(
                    cp, np, G, P, Q, max_bytes=5 * G["data"][0].nbytes, exact=True, prefetch=False
                )
            with self.subTest(mode=mode):
                L = D["likelihood"](D, D["P"], D["Q"])
                self.assertIn("like_shared", D)
                np.testing.assert_allclose(L, ref, atol=1e-8, rtol=3e-14)

    def test_shared_scores_preserve_grouping_bounds_missing_calls_and_tails(self):
        cp = loadCupy()
        K, block = 16, gpu._kernelConfiguration(16)[0]
        names = ("packed_loglike", "packed_loglike_shared")
        kern, _ = gpu._compileKernels(cp, K, block, names)
        rng = np.random.default_rng(31241)
        for M, N in ((1, 1), (3, 31), (4, 32), (5, 33), (7, 257), (17, 1024), (19, 4101)):
            P = rng.uniform(0.1, 0.9, (M, K))
            P[0] = 1e-5
            if M > 1:
                P[1] = 1.0 - 1e-5
            Q = rng.dirichlet(np.ones(K), N)
            x = rng.integers(0, 3, (M, N), dtype=np.uint8)
            x[2::7] = 9
            x[::3, ::13] = 9
            G = packGenotypes(x)
            with self.subTest(M=M, N=N), cp.cuda.Stream(non_blocking=True):
                p, q, B = cp.asarray(P), cp.asarray(Q), cp.asarray(G["data"])
                ref, out = cp.empty(M), cp.empty(M)
                args = (B, np.int32(M), np.int32(N), np.int32(G["data"].shape[1]), p, q)
                kern["packed_loglike"]((M,), (block,), (*args, ref), shared_mem=block * 8)
                kern["packed_loglike_shared"](
                    ((M + 3) // 4,), (block * 4,), (*args, out), shared_mem=block * 8
                )
                np.testing.assert_array_equal(out.get(), ref.get())

    def test_cuda_grouped_scores_allow_stationary_called_convergence(self):
        loadCupy()
        m, n, k = 7, 4099, 5
        G = packGenotypes(np.ones((m, n), dtype=np.uint8))
        P, Q = np.full((m, k), 0.5), np.full((n, k), 1.0 / k)
        ref = m * n * np.log(0.25)
        for fixed in (False, True):
            p, q, likes = P.copy(), Q.copy(), []
            run = {
                "iter": 5,
                "tole": 1e-9,
                "check": 100,
                "quiet": True,
                "save": lambda _p, _q, L, _it: likes.append(L),
            }
            with self.subTest(fixed=fixed):
                res = gpu.sqpRun(G, p, q, np.full(n, 2.0 * m), None, run, fixed=fixed)
                self.assertTrue(res["conv"])
                self.assertEqual(res["status"], "converged")
                self.assertLess(res["iter"], run["iter"])
                self.assertTrue(np.isfinite(res["like"]))
                self.assertFalse(kernels.scoreImproves(res["like"], likes[0]))
                np.testing.assert_allclose(res["like"], ref, atol=1e-8, rtol=3e-14)
                np.testing.assert_allclose(p, P, atol=2e-12, rtol=0.0)
                np.testing.assert_allclose(q, Q, atol=2e-12, rtol=0.0)
                assertValid(p, q)

    def test_cuda_checkpoints_preserve_accepted_parameters_on_resume(self):
        loadCupy()
        called, gl, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
        for likelihood in (False, True):
            for fixed in (False, True):
                with (
                    self.subTest(likelihood=likelihood, fixed=fixed),
                    tempfile.TemporaryDirectory() as dr,
                ):
                    G = gl if likelihood else packGenotypes(called)
                    fn = gpu.likelihoodRun if likelihood else gpu.sqpRun
                    mode = "projection" if fixed else "unsupervised"
                    path = Path(dr) / "fit.ckpt"
                    seen = []

                    def save(p, q, L, it):
                        assertValid(p, q)
                        self.assertAlmostEqual(L, kernels.loglikeMissing(G, p, q), places=8)
                        app.saveCheckpoint(path, p, q, L, it, mode, 1, "fixture")
                        seen.append((it, L))

                    p, q = P.copy(), Q.copy()
                    run = {"iter": 3, "tole": 0.0, "check": 100, "quiet": True, "save": save}
                    nrm = np.full(13, 62.0)
                    with patch.object(defaults, "CHECKPOINT_INTERVAL", 1):
                        res = fn(G, p, q, nrm, None, run, fixed=fixed)
                        a, b, L, it = app.loadCheckpoint(path, 31, 13, 3, mode, 1, "fixture")
                        self.assertEqual((L, it), (res["like"], res["iter"]))
                        np.testing.assert_array_equal(b, q)
                        if fixed:
                            self.assertIsNone(a)
                            np.testing.assert_array_equal(p, P)
                            a = P.copy()
                        else:
                            np.testing.assert_array_equal(a, p)
                        run.update(iter=2, off=it)
                        resumed = fn(G, a, b, nrm, None, run, L0=L, fixed=fixed)
                    self.assertGreater(resumed["iter"], it)
                    self.assertGreaterEqual(resumed["like"], L)
                    self.assertTrue(
                        all(y[0] >= x[0] and y[1] >= x[1] for x, y in zip(seen, seen[1:]))
                    )
                    a, b, L, it = app.loadCheckpoint(path, 31, 13, 3, mode, 1, "fixture")
                    self.assertEqual((L, it), (resumed["like"], resumed["iter"]))
                    with np.load(path, allow_pickle=False) as dat:
                        self.assertEqual("P" in dat.files, not fixed)

    def test_cuda_small_blas_maps_refresh_parameters(self):
        cp = loadCupy()
        rng = np.random.default_rng(742)
        for M, N, K in (
            *((257, 141, k) for k in (4, 5, 8, 10, 12, 16)),
            *((8193, 73, k) for k in (4, 7, 16)),
        ):
            p, q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
            geno = rng.binomial(2, p @ q.T).astype(np.uint8)
            geno[::13, ::11] = 9
            G = packGenotypes(geno)
            D = gpu._residentBackend(cp, np, G, p, q, mixed=True)
            po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
            for mixed in (True, True, False):
                with self.subTest(M=M, N=N, K=K, mixed=mixed):
                    p, q = 0.98 * p + 0.01, 0.98 * q + 0.02 / K
                    D["P"].set(p)
                    D["Q"].set(q)
                    pr, qr = np.empty_like(p), np.empty_like(q)
                    functions.sqpMap(G, p, q, pr, qr, functions.sqpState(p, q))
                    D["map"](D, D["P"], D["Q"], po, qo, mixed)
                    a, b = po.get(), qo.get()
                    tol = 2e-4 if mixed else 2e-10
                    np.testing.assert_allclose(a, pr, atol=tol, rtol=tol)
                    np.testing.assert_allclose(b, qr, atol=tol, rtol=tol)
                    assertValid(a, b)
            del D, po, qo
        gpu._releaseCuda(cp)

    def test_cuda_streamed_pair_preserves_rotations_and_tails(self):
        cp = loadCupy()
        rng = np.random.default_rng(751)
        M, N = 257, 141
        for K in range(4, 11):
            p = rng.uniform(0.1, 0.9, (M, K))
            q = rng.dirichlet(np.ones(K), N)
            geno = rng.binomial(2, p @ q.T).astype(np.uint8)
            geno[::13, ::11] = 9
            geno[3], geno[:, 4] = 9, 9
            B = packGenotypes(geno)["data"]
            with tempfile.TemporaryDirectory() as dr:
                path = Path(dr) / "packed.npy"
                np.save(path, B)
                raw = np.load(path, mmap_mode="r")
                G = packedGenotypes(np.asarray(raw), N, mapped=True)
                D = gpu._streamedBackend(
                    cp, np, G, p, q, max_bytes=B.nbytes, prefetch=True, exact=True, mixed=True
                )
                for key in ("G_cache", "cache_rows", "cache_ready"):
                    D.pop(key, None)
                ny = 80 if K == 8 else 3
                D = gpu._prepareOptimizer(D, q[-ny:], False)
                p, q, p1, p2, q1, q2 = (D[key] for key in ("P", "Q", "p1", "p2", "q1", "q2"))
                self.assertTrue(D["async_tiles"])
                self.assertFalse(D["G_host"].flags.writeable)
                for x in (p1, p2, q1, q2):
                    x.fill(cp.nan)
                with patch.object(gpu, "_streamedQMap", side_effect=AssertionError("No scratch")):
                    self.assertFalse(gpu._streamedPair(D, p, q, p1, p2, q1, q2))
                for x in (p1, p2, q1, q2):
                    self.assertTrue(np.isnan(x.get()).all())
                del x
                W = D["tiled"]
                D["chunk"] = 19
                W["m"], W["n"] = 32, 64
                with ThreadPoolExecutor(max_workers=1) as pool:
                    D["copy_pool"] = pool
                    for rot in range(3):
                        with self.subTest(K=K, rotation=rot):
                            if rot:
                                self.assertIsNot(p2, D["p2"])
                            D["map"](D, p, q, p1, q1, True)
                            D["map"](D, p1, q1, p2, q2, True)
                            ref = [x.get() for x in (p1, p2, q1, q2)]
                            p2.fill(cp.nan)
                            size = cp.get_default_memory_pool().used_bytes()
                            self.assertTrue(gpu._streamedPair(D, p, q, p1, p2, q1, q2))
                            got = [x.get() for x in (p1, p2, q1, q2)]
                            for a, b in zip(got, ref, strict=True):
                                np.testing.assert_array_equal(a, b)
                            self.assertEqual(cp.get_default_memory_pool().used_bytes(), size)
                            assertValid(got[1], got[3])
                            np.testing.assert_array_equal(got[3][-ny:], D["y_val"].get())
                            p, p1, p2 = p2, p, p1
                            q, q1, q2 = q2, q, q1
                np.testing.assert_array_equal(raw, B)
                del D, W, p, q, p1, p2, q1, q2, G, raw
            gpu._releaseCuda(cp)

    def test_cuda_exact_q_shards_preserve_native_solves_and_frozen_tails(self):
        cp = loadCupy()
        rng = np.random.default_rng(748)
        M, N = 257, 141
        geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
        geno[::13, ::11] = 9
        G = packGenotypes(geno)
        for K in (4, 5, 8, 10, 16):
            p, q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
            D = gpu._residentBackend(cp, np, G, p, q, mixed=True)
            gpu._prepareSupervision(D, q[-3:])
            W = D["blas"]
            W["g64"], W["h64"] = W["g64"][:37], W["h64"][:37]
            out, ref = cp.empty_like(D["Q"]), cp.empty_like(D["Q"])
            D["blas"] = None
            gpu._residentQMap(D, D["P"], D["Q"], ref)
            D["blas"] = W
            fns = (None,) if W["solve"] is None else (W["solve"], None)
            for solve in fns:
                with self.subTest(K=K, cooperative=solve is not None):
                    W["solve"] = solve
                    gpu._residentQMap(D, D["P"], D["Q"], out)
                    np.testing.assert_array_equal(out.get(), ref.get())
                    np.testing.assert_array_equal(out[-3:].get(), q[-3:])
            del D, W, out, ref
        gpu._releaseCuda(cp)

    def test_cuda_exact_phase_releases_mixed_storage_without_changing_maps(self):
        cp = loadCupy()
        rng = np.random.default_rng(749)
        M, N = 257, 141
        G = packGenotypes(rng.integers(0, 3, (M, N), dtype=np.uint8))
        for K in (5, 16, 17, 32):
            p, q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
            for resident in (False, True):
                with self.subTest(K=K, resident=resident):
                    D = (
                        gpu._residentBackend(cp, np, G, p, q, mixed=True)
                        if resident
                        else gpu._streamedBackend(
                            cp, np, G, p, q, max_bytes=2048, prefetch=False, exact=True, mixed=True
                        )
                    )
                    po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    D["map"](D, D["P"], D["Q"], po, qo)
                    ref = po.get(), qo.get()
                    before = cp.get_default_memory_pool().used_bytes()
                    gpu._releaseMixed(D)
                    self.assertLess(cp.get_default_memory_pool().used_bytes(), before)
                    D["map"](D, D["P"], D["Q"], po, qo)
                    np.testing.assert_array_equal(po.get(), ref[0])
                    np.testing.assert_array_equal(qo.get(), ref[1])
                    del D, po, qo
        gpu._releaseCuda(cp)

    def test_cuda_q_curvature_refreshes_after_parameter_updates(self):
        cp = loadCupy()
        rng = np.random.default_rng(741)
        M, N = 257, 141
        geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
        geno[::13, ::11] = 9
        G = packGenotypes(geno)
        for K in (10, 12, 16):
            p, q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
            D = gpu._residentBackend(cp, np, G, p, q, mixed=True)
            W = D["blas"]
            W["m"], W["n"] = 64, 64
            po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
            pf, qf = cp.empty_like(po), cp.empty_like(qo)
            solve, tile = W["solve_q"], W["solve"]
            states, prev = [], None

            def record(grid, block, args):
                tiled = len(args) == 8
                i = 4 if tiled else 3
                states.append((args[i].copy(), args[i + 1].copy()))
                (tile if tiled else solve)(grid, block, args)

            W["solve_q"] = record
            W["solve"] = record if tile is not None else None
            for step in range(2):
                p, q = 0.99 * p + 0.005, 0.99 * q + 0.01 / K
                a, b = cp.asarray(p), cp.asarray(q)
                F = gpu._residentBackend(cp, np, G, p, q, mixed=True)
                V = F["blas"]
                V["m"], V["n"] = 64, 64
                V["solve_q"] = record
                V["solve"] = record if tile is not None else None
                with self.subTest(K=K, step=step):
                    states.clear()
                    gpu._blasMap(D, a, b, qo, True)
                    got = [cp.concatenate([x[i] for x in states]).get() for i in (0, 1)]
                    states.clear()
                    gpu._blasMap(F, F["P"], F["Q"], qf, True)
                    ref = [cp.concatenate([x[i] for x in states]).get() for i in (0, 1)]
                    for x, y in zip(got, ref, strict=True):
                        np.testing.assert_array_equal(x, y)
                    np.testing.assert_array_equal(qo.get(), qf.get())
                    if prev is not None:
                        for x, y in zip(got, prev, strict=True):
                            self.assertGreater(float(np.max(np.abs(x - y))), 0.0)
                    prev = got
                    for mixed in (True, False):
                        D["map"](D, a, b, po, qo, mixed)
                        F["map"](F, F["P"], F["Q"], pf, qf, mixed)
                        np.testing.assert_array_equal(po.get(), pf.get())
                        np.testing.assert_array_equal(qo.get(), qf.get())
                        assertValid(po.get(), qo.get())
                del F, V
            del D, W, po, qo, pf, qf
        gpu._releaseCuda(cp)

    def test_cuda_tiled_blas_maps_match_cpu_with_tails_folds_and_supervision(self):
        cp = loadCupy()
        rng = np.random.default_rng(729)
        M, N = 2049, 4097
        for K in (4, 8, 16):
            with self.subTest(K=K):
                p = rng.uniform(0.1, 0.9, (M, K))
                q = rng.dirichlet(np.ones(K), N)
                np.clip(q, 1e-5, 1.0 - 1e-5, out=q)
                q /= q.sum(axis=1, keepdims=True)
                geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
                geno[::13, ::11] = 9
                geno[5, :], geno[:, 7] = 9, 9
                G = packGenotypes(geno)
                y = None
                if K == 8:
                    G = kernels.foldView(G, 2, 5, 8271)
                    y = np.zeros(N, dtype=np.uint8)
                    y[::17] = np.resize(np.arange(1, K + 1, dtype=np.uint8), y[::17].shape)
                    kernels.superQ(q, y)
                p_ref, q_ref = np.empty_like(p), np.empty_like(q)
                functions.sqpMap(G, p, q, p_ref, q_ref, functions.sqpState(p, q, M, N), y)
                D = gpu._residentBackend(cp, np, G, p, q, mixed=True)
                gpu._prepareSupervision(D, y)
                self.assertIsNotNone(D["blas"])
                po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                stream = cp.cuda.Stream(non_blocking=True)
                blas = cp.cuda.cublas
                handle = cp.cuda.device.get_cublas_handle()
                mode, math = blas.getPointerMode(handle), blas.getMathMode(handle)
                try:
                    blas.setPointerMode(handle, blas.CUBLAS_POINTER_MODE_DEVICE)
                    blas.setMathMode(handle, blas.CUBLAS_TENSOR_OP_MATH)
                    with stream:
                        D["map"](D, D["P"], D["Q"], po, qo, mixed=True)
                    stream.synchronize()
                    self.assertEqual(blas.getPointerMode(handle), blas.CUBLAS_POINTER_MODE_DEVICE)
                    self.assertEqual(blas.getMathMode(handle), blas.CUBLAS_TENSOR_OP_MATH)
                finally:
                    blas.setPointerMode(handle, mode)
                    blas.setMathMode(handle, math)
                pp, qq = cp.asnumpy(po), cp.asnumpy(qo)
                np.testing.assert_allclose(pp, p_ref, atol=2e-4, rtol=2e-4)
                np.testing.assert_allclose(qq, q_ref, atol=2e-4, rtol=2e-4)
                assertValid(pp, qq)
                if y is not None:
                    np.testing.assert_allclose(qq[y > 0], q[y > 0], atol=1e-15, rtol=0)
                p0 = cp.asnumpy(D["P"])
                D["map_q"](D, D["P"], D["Q"], qo, mixed=True)
                np.testing.assert_array_equal(cp.asnumpy(D["P"]), p0)
                np.testing.assert_allclose(cp.asnumpy(qo), q_ref, atol=2e-4, rtol=2e-4)
                D["map"](D, D["P"], D["Q"], po, qo)
                np.testing.assert_allclose(cp.asnumpy(po), p_ref, atol=2e-10, rtol=2e-10)
                np.testing.assert_allclose(cp.asnumpy(qo), q_ref, atol=2e-10, rtol=2e-10)
        cp.get_default_memory_pool().free_all_blocks()

    def test_cuda_tiled_weights_preserve_missing_values_and_probability_clamps(self):
        cp = loadCupy()
        geno = np.array([[0, 1, 2, 9, 0], [1, 2, 0, 1, 9]], dtype=np.uint8)
        G = packGenotypes(geno)
        prob = np.array([[0, 1, 0.5, 0.5, 1], [1, 0, 0, 0.25, 0]], dtype=np.float32)
        score = cp.asarray(prob)
        weight = cp.empty_like(score)
        block, _, _ = gpu._kernelConfiguration(4)
        kern, _ = gpu._compileKernels(cp, 4, block, ("packed_weights32",))
        kern["packed_weights32"](
            (1,),
            (256,),
            (
                cp.asarray(G["data"]),
                np.int32(2),
                np.int32(5),
                np.int32(2),
                np.int32(0),
                np.int32(0),
                score,
                weight,
            ),
        )
        h = np.clip(prob, np.float32(1e-7), np.float32(1) - np.float32(1e-7)).astype(np.float64)
        s1, s0 = geno / h, (2.0 - geno) / (1.0 - h)
        s, w = s1 - s0, s1 / h + s0 / (1.0 - h)
        s[geno == 9], w[geno == 9] = 0.0, 0.0
        np.testing.assert_allclose(cp.asnumpy(score), s, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(cp.asnumpy(weight), w, rtol=1e-6, atol=1e-6)

    def test_cuda_high_k_statistics_match_cpu_when_available(self):
        cp = loadCupy()

        rng = np.random.default_rng(618)
        M, N, K = 96, 48, 8
        p = rng.uniform(0.1, 0.9, (M, K))
        q = rng.dirichlet(np.ones(K), N)
        geno = packGenotypes(rng.binomial(2, p @ q.T).astype(np.uint8))
        p_ref, q_ref = np.empty_like(p), np.empty_like(q)
        functions.sqpMap(geno, p, q, p_ref, q_ref, functions.sqpState(p, q, M, N))

        D = gpu._residentBackend(cp, np, geno, p, q, mixed=True)
        p_out, q_out = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
        D["map"](D, D["P"], D["Q"], p_out, q_out)
        np.testing.assert_allclose(cp.asnumpy(p_out), p_ref, atol=2e-11, rtol=2e-11)
        np.testing.assert_allclose(cp.asnumpy(q_out), q_ref, atol=2e-11, rtol=2e-11)

        D["map"](D, D["P"], D["Q"], p_out, q_out, mixed=True)
        p_mixed, q_mixed = cp.asnumpy(p_out), cp.asnumpy(q_out)
        np.testing.assert_allclose(p_mixed, p_ref, atol=2e-4, rtol=2e-4)
        np.testing.assert_allclose(q_mixed, q_ref, atol=2e-4, rtol=2e-4)
        assertValid(p_mixed, q_mixed)
        cp.get_default_memory_pool().free_all_blocks()

    def test_cuda_high_k_run_is_monotone_when_available(self):
        cp = loadCupy()

        rng = np.random.default_rng(20260901)
        for K in (*range(2, 10), 10, 12, 16):
            with self.subTest(K=K):
                M, N = 48, 32
                p = rng.uniform(0.1, 0.9, (M, K))
                q = rng.dirichlet(np.ones(K), N)
                geno = rng.binomial(2, p @ q.T).astype(np.uint8)
                geno[::11, ::9] = 9
                packed = packGenotypes(geno)
                q_nrm = 2.0 * np.count_nonzero(geno != 9, axis=0)
                L0 = kernels.loglikeMissing(packed, p, q)
                res = gpu.sqpRun(
                    packed,
                    p,
                    q,
                    q_nrm.astype(np.float64),
                    None,
                    {"iter": 3, "tole": 0.0, "check": 10, "quiet": True},
                    L0=L0,
                )
                self.assertGreaterEqual(res["like"], L0)
                np.testing.assert_almost_equal(
                    kernels.loglikeMissing(packed, p, q), res["like"], decimal=8
                )
                assertValid(p, q)
        cp.get_default_memory_pool().free_all_blocks()

    def test_cuda_cv_kernels_match_cpu_when_available(self):
        cp = loadCupy()

        geno = G[:37, :19].copy()
        geno[::7, ::5] = 9
        packed = packGenotypes(geno)
        fold, folds, seed = 2, 5, 7219873
        expected, nrm_ref = maskFold(packed, fold, folds, seed)
        view = kernels.foldView(packed, fold, folds, seed)
        p, q = P[:37].copy(), Q[:19].copy()
        dev_ref = kernels.devianceFold(packed, p, q, fold, folds, seed)

        resident = gpu._residentBackend(cp, np, view, p, q)
        actual = packedGenotypes(cp.asnumpy(resident["G"]), 19)
        np.testing.assert_array_equal(_unpack(actual), _unpack(expected))
        np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(resident)), nrm_ref)
        dev_obs = gpu._foldDeviance(resident, resident["P"], resident["Q"])
        np.testing.assert_almost_equal(dev_obs[0], dev_ref[0], decimal=8)
        self.assertEqual(dev_obs[1], dev_ref[1])

        streamed = gpu._streamedBackend(
            cp, np, view, p, q, max_bytes=2 * packed["data"].shape[1], prefetch=False
        )
        np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(streamed)), nrm_ref)
        dev_obs = gpu._foldDeviance(streamed, streamed["P"], streamed["Q"])
        np.testing.assert_almost_equal(dev_obs[0], dev_ref[0], decimal=8)
        self.assertEqual(dev_obs[1], dev_ref[1])
        cp.get_default_memory_pool().free_all_blocks()

    def test_cuda_bootstrap_handoff_when_available(self):
        cp = loadCupy()
        geno = G[:80, :40]
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            prefix = root / "tiny"
            out = root / "gpu"
            bim = "".join(f"1 rs{j} {j / 10} {j + 1} A C\n" for j in range(geno.shape[0]))
            writePlink(prefix, geno, bim=bim)
            args = buildParser().parse_args(
                [
                    "--bfile",
                    str(prefix),
                    "-k",
                    "3",
                    "--gpu",
                    "--iter",
                    "1",
                    "--bootstrap",
                    "2",
                    "--bootstrap-block",
                    "10",
                    "--no-freqs",
                    "--out",
                    str(out),
                ]
            )
            with redirect_stdout(StringIO()):
                app.main(args)
            se = np.loadtxt(f"{out}.K3.s42.Q_se")
            self.assertEqual(se.shape, Q.shape)
            self.assertTrue(np.all(np.isfinite(se)))
        cp.get_default_memory_pool().free_all_blocks()

    def test_cuda_called_modes_are_monotone_when_available(self):
        cp = loadCupy()

        geno = packGenotypes(G[:80, :24])
        q_nrm = np.full(24, 160.0)
        run = {"iter": 3, "tole": 0.0, "check": 10, "quiet": True}

        p = P[:80].copy()
        p0 = p.copy()
        q = Q[:24].copy()
        L0 = kernels.loglike(geno, p, q)
        res = gpu.sqpRun(geno, p, q, q_nrm, None, run, L0=L0, fixed=True)
        np.testing.assert_array_equal(p, p0)
        self.assertGreaterEqual(res["like"], L0)
        assertValid(p, q)

        p = P[:80].copy()
        q = Q[:24].copy()
        y = np.zeros(24, dtype=np.uint8)
        y[::4] = np.resize(np.arange(1, K + 1, dtype=np.uint8), y[::4].shape)
        kernels.superQ(q, y)
        L0 = kernels.loglike(geno, p, q)
        res = gpu.sqpRun(geno, p, q, q_nrm, y, run, L0=L0)
        expected = np.random.default_rng(12).random(q.shape)
        kernels.initQ(expected, y)
        np.testing.assert_array_equal(q[y > 0], expected[y > 0])
        self.assertGreaterEqual(res["like"], L0)
        assertValid(p, q)
        cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    unittest.main()
