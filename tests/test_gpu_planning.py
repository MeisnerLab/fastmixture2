"""Host-side regression tests for CUDA planning, dispatch, validation, and memory budgets."""

__author__ = "Jonas Meisner"

import mmap
import os
import tempfile
import threading
import unittest
import weakref
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
from helpers import (
    assertSvd,
    assertValid,
    cudaAux,
    cudaEmpty,
    cudaMemory,
    fakeCupy,
    makeEmFixture,
    makeFixture,
    makeLikelihoodFixture,
    makeProjectionFixture,
    packGenotypes,
)

from fastmixture2 import defaults, functions, gpu, kernels, plink, shared, svd, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.gpu import _likelihoodBacktrackProposal
from fastmixture2.kernels import isFoldMasked, packedGenotypes

M, N, K, G, P, Q = makeFixture()

_TILED_NAMES = (
    "tile_solve",
    "tile_weights",
    "tile_weights32",
    "likelihood_weights32",
    "tile_outer",
    "tile_outer32",
    "tile_cast_outer32",
    "add_stats32",
)
_EXACT_TILED_NAMES = ("tile_weights", "tile_outer", "tile_solve")


### Return independent stubs for requested CUDA kernels
def _fakeKernels(_cp, _K, _block, names, **_kw):
    return {name: MagicMock() for name in names}, 0.0


### Build one valid small CUDA optimizer boundary
def _state(M=8, N=5, K=3):
    X = kernels.packedGenotypes(np.full((M, (N + 3) // 4), 255, dtype=np.uint8), N)
    p = np.full((M, K), 0.4)
    q = np.full((N, K), 1.0 / K)
    return X, p, q, np.full(N, 2.0 * M)


### Check GPU planning, compilation, dispatch, and validation without CUDA
class GpuPlanningTest(unittest.TestCase):
    def test_shared_scores_preserve_native_routes_and_reuse_symbols(self):
        for K, N, gl, rows in (
            (15, 4099, False, 1),
            (16, 1023, False, 1),
            (16, 1024, False, 4),
            (17, 4099, False, 4),
            (44, 4099, False, 4),
            (45, 4099, False, 4),
            (64, 4099, False, 4),
            (128, 4099, False, 4),
            (15, 4099, True, 1),
            (16, 1023, True, 1),
            (16, 1024, True, 4),
            (17, 4099, True, 4),
            (44, 4099, True, 4),
            (45, 4099, True, 4),
            (64, 4099, True, 4),
            (128, 4099, True, 4),
        ):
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
            p, q, out = np.empty((7, K)), np.empty((N, K)), np.empty(7)
            name = "likelihood_loglike_shared" if gl else "packed_loglike_shared"
            with (
                self.subTest(K=K, N=N, gl=gl),
                patch.object(gpu, "_compileKernels", return_value=({name: tiled}, 0.0)) as comp,
            ):
                for _ in range(2):
                    gpu._scoreTile(D, None, p, q, out)
                self.assertEqual(comp.call_count, int(rows == 4))
                if rows == 4:
                    self.assertEqual(comp.call_args.args[3], (name,))
                    self.assertEqual(comp.call_args.kwargs, {"gl": gl, "opt": gl})
                self.assertEqual(tiled.call_count, 2 if rows == 4 else 0)
                self.assertEqual(base.call_count, 2 if rows == 1 else 0)
                fn = tiled if rows == 4 else base
                self.assertEqual(fn.call_args.args[0], ((7 + rows - 1) // rows,))
                self.assertEqual(fn.call_args.args[1], (block * rows,))
                if rows == 4:
                    qtile = 32 if K > 44 else K
                    self.assertLessEqual(
                        8 * (qtile * (block + 1) + rows * K) + D["like_mem"], 48 << 10
                    )

    def test_small_resident_panels_select_blas_by_k_and_precision(self):
        cp, _, _ = fakeCupy(array_empty=True)
        for M, N in ((1, 1), (23, 11)):
            GL = kernels.likelihoodData(np.full((M, N, 3), 1 / 3, np.float32))
            B = kernels.packedGenotypes(np.zeros((M, (N + 3) // 4), np.uint8), N)
            for K in range(1, 18):
                p, q = np.full((M, K), 0.4), np.full((N, K), 1 / K)
                for mixed in (False, True):
                    for fixed in (False, True):
                        with (
                            self.subTest(M=M, N=N, K=K, mixed=mixed, fixed=fixed),
                            patch.object(gpu, "_compileKernels", side_effect=_fakeKernels),
                            patch.object(gpu, "_tiledBackend", return_value="tiled") as tiled,
                        ):
                            D = gpu._likelihoodResidentBackend(
                                cp, np, GL, p, q, mixed=mixed, fixed=fixed
                            )
                            if K <= 16:
                                C = gpu._residentBackend(cp, np, B, p, q, mixed=mixed, fixed=fixed)
                        if K > 16:
                            self.assertEqual(D, "tiled")
                            self.assertEqual(
                                tiled.call_args.kwargs, {"gl": True, "fixed": fixed, "mixed": mixed}
                            )
                            continue
                        tiled.assert_not_called()
                        self.assertEqual("tiled" in D, K >= 8 and not fixed)
                        self.assertNotIn("tiled", C)
                        self.assertEqual(C["blas"] is not None, mixed and K >= 4)
                        self.assertEqual(C["q_sqp32"] is not None, mixed and K < 4)
                        self.assertEqual(C["p_sqp"] is None, fixed)
                        self.assertEqual(D["blas"] is not None, mixed and K >= 4)
                        self.assertEqual(D["q_sqp32"] is not None, mixed and K <= 3)
                        self.assertEqual("p_sqp" not in D, fixed)
                        if not fixed:
                            self.assertEqual(D["p_sqp32"] is not None, mixed and K <= 3)
                        if D["blas"] is not None:
                            self.assertEqual(D["blas"]["solve_p"] is None, fixed)
                            self.assertEqual(D["blas"]["solve"] is not None, K >= 8)
                            self.assertEqual(C["blas"]["solve_p"] is None, fixed)
                            self.assertEqual(C["blas"]["solve"] is not None, K >= 8)
                        if "tiled" in D:
                            self.assertNotIn("p32", D["tiled"])

    def test_gpu_blas_workspace_is_bounded(self):
        names = (
            "add_stats32",
            "tile_weights32",
            "outer32",
            "solve_q_statistics",
            "accumulate_q_packed",
        )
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
                cp = cudaMemory([64 << 30], 64 << 30)
                D = {
                    "cp": cp,
                    "np": np,
                    "M": M,
                    "N": N,
                    "K": K,
                    "P": cp.empty((M, K)),
                    "Q": cp.empty((N, K)),
                }
                W = gpu._blasWorkspace(D, dict.fromkeys(names))
                size = sum(W[k].nbytes for k in ("s", "w", "z", "t", "g64", "h64"))
                self.assertLessEqual(size, defaults.SQP_BLAS_WORKSPACE_BYTES)
                self.assertEqual(W["m"], m)
                self.assertLessEqual(W["n"], min(N, 4096))
                self.assertEqual(W["p"].nbytes + W["q"].nbytes, 4 * K * (M + N))

    def test_select_backend_memory_budget_accounts_for_mirrors_supervision_and_cv(self):
        M, N, total = 23, 11, 16 << 30
        reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
        called = packGenotypes(np.zeros((M, N), dtype=np.uint8))
        gl_data = kernels.likelihoodData(np.full((M, N, 3), 1 / 3, np.float32))
        for gl, X in ((False, called), (True, gl_data)):
            res_fn = "_likelihoodResidentBackend" if gl else "_residentBackend"
            for K in (1, 3, 4, 5, 16, 17):
                p, q = np.full((M, K), 0.4), np.full((N, K), 1 / K)
                for fixed in (False, True):
                    for run in ({"iter": 2}, {"iter": 10}, {"iter": 10, "off": 1}):
                        mixed = (
                            not run.get("off")
                            and run["iter"] > defaults.GPU_SQP_EXACT_POLISH_ITERATIONS
                        )
                        size = X["data"].nbytes + 8 * (p.size + q.size)
                        size += gpu._optimizerBytes(M, N, K, fixed) + 8 * (M + (N if gl else 0))
                        size += 64 << 20
                        if mixed and 4 <= K <= 16:
                            size += 4 * (p.size + q.size)
                        for free in (size + reserve, size + reserve - 1):
                            cp, _, _ = fakeCupy(free=free, total=total)
                            with (
                                self.subTest(gl=gl, K=K, fixed=fixed, run=run, free=free),
                                patch.object(gpu, res_fn, return_value="resident") as resident,
                                patch.object(gpu, "_streamedRetry", return_value="streamed"),
                                patch.object(
                                    gpu, "_prepareOptimizer", side_effect=lambda D, *_args: D
                                ),
                            ):
                                mode = gpu._selectBackend(cp, np, X, p, q, run, gl=gl, fixed=fixed)
                            want = "resident" if free == size + reserve else "streamed"
                            self.assertEqual(mode, want)
                            if mode == "resident":
                                self.assertEqual(resident.call_args.kwargs["mixed"], mixed)

        # Supervision bytes push borderline panels to streaming
        X, p, q, _ = _state(M=200, N=100, K=3)
        y = np.ones(q.shape[0], dtype=np.uint8)
        base = X["data"].nbytes + 8 * (p.size + q.size) + gpu._optimizerBytes(200, 100, 3)
        base += 8 * 200 + (64 << 20)
        cp, _, _ = fakeCupy(free=base + reserve + gpu._supervisionBytes(np, y) - 1, total=total)
        with (
            patch.object(gpu, "_residentBackend", return_value="resident") as resident,
            patch.object(gpu, "_streamedBackend", return_value="streamed"),
            patch.object(gpu, "_prepareOptimizer", side_effect=lambda D, *_args: D),
        ):
            self.assertEqual(gpu._selectBackend(cp, np, X, p, q, {}, y=y), "streamed")
            resident.assert_not_called()

        # Likelihood CV memory budget includes per-marker deviance and sample count scratch
        _, X, p, q = makeLikelihoodFixture(M=3, N=100, K=2)
        X = kernels.foldView(X, 0, 2, 7)
        cv_total = 10 << 30
        cv_reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, cv_total // 10)
        cv_base = X["data"].nbytes + 8 * (p.size + q.size) + 8 * (3 + 100) + (64 << 20)
        cp, _, _ = fakeCupy(free=cv_reserve + cv_base + 16 * 3 - 1, total=cv_total)
        with (
            patch.object(gpu, "_optimizerBytes", return_value=0),
            patch.object(gpu, "_supervisionBytes", return_value=0),
            patch.object(gpu, "_likelihoodResidentBackend") as resident,
            patch.object(gpu, "_streamedRetry", return_value="streamed") as streamed,
        ):
            self.assertEqual(gpu._selectBackend(cp, np, X, p, q, {}, gl=True), "streamed")
            resident.assert_not_called()
            streamed.assert_called_once()

    def test_gpu_resident_oom_falls_back_to_streaming(self):
        cp, pool, _ = fakeCupy()
        sync = MagicMock()
        cp.cuda.runtime.deviceSynchronize = sync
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

    def test_gpu_optimizer_storage_and_kernel_configs(self):
        m, n, k = 1_000, 200, 8
        called = 16 + 8 * defaults.ZAL_DEPTH
        self.assertEqual(gpu._optimizerBytes(m, n, k), called * (m + n) * k)
        self.assertEqual(gpu._optimizerBytes(m, n, k, fixed=True), called * n * k)
        for comp in (7, 8, 9, 10):
            block, shared_mem, _ = gpu._kernelConfiguration(comp)
            stats = comp + comp * (comp + 1) // 2
            width = block // 32 if comp >= 8 else block
            self.assertEqual(shared_mem, stats * width * 8)
        for gl in (False, True):
            for fixed in (False, True):
                D = {"cp": np, "P": P, "Q": Q, "gl": gl}
                gpu._prepareOptimizer(D, None, fixed)
                size = sum(D[key].nbytes for key in ("p1", "p2", "q1", "q2") if D[key] is not None)
                size += sum(D["Z"][key].nbytes for key in ("up", "vp", "uq", "vq"))
                self.assertEqual(size, gpu._optimizerBytes(M, N, K, fixed))

    def test_resident_backends_compile_mode_and_fold_kernels(self):
        cp, _, _ = fakeCupy(array_empty=True)
        requested = []

        def record(_cp, _K, _block, names, **_kw):
            requested.extend(names)
            return {name: MagicMock() for name in names}, 0.0

        with patch.object(gpu, "_compileKernels", side_effect=record):
            D = gpu._residentBackend(cp, np, packGenotypes(G), P, Q, mixed=True, fixed=True)
        self.assertIn("update_q_packed", requested)
        self.assertIn("update_q_packed_fp32", requested)
        self.assertNotIn("update_p_packed", requested)
        self.assertNotIn("update_p_packed_fp32", requested)
        self.assertTrue(D["map"] is None and D["p_sqp"] is None and D["p_sqp32"] is None)

        for masked in (False, True):
            _, X, p, q = makeLikelihoodFixture(M=12, N=5)
            if masked:
                X = kernels.foldView(X, 1, 3, 71)
            compiled = {}

            def compileGl(_cp, _K, _block, names, **_kw):
                compiled.update({name: MagicMock() for name in names})
                return compiled, 0.0

            with (
                self.subTest(masked=masked),
                patch.object(gpu, "_compileKernels", side_effect=compileGl),
            ):
                D = gpu._likelihoodResidentBackend(cp, np, X, p, q)
                self.assertIs(D["p_map"], compiled["update_p_likelihood"])
                self.assertIs(D["q_map"], compiled["update_q_likelihood"])
                self.assertTrue(all(k not in D for k in ("p_map32", "q_map32", "batch_map")))
                self.assertNotIn("update_p_likelihood_fp32", compiled)
                self.assertNotIn("update_q_likelihood_fp32", compiled)
                if masked:
                    self.assertIs(D["fold_mask"], compiled["mask_likelihood_fold"])
                    self.assertIs(D["fold_deviance"], compiled["deviance_fold_likelihood"])
                    self.assertEqual(D["fold_mask"].call_count, 1)

        _, X, p, q = makeLikelihoodFixture(M=12, N=5)
        requested.clear()
        with patch.object(gpu, "_compileKernels", side_effect=record):
            D = gpu._likelihoodResidentBackend(cp, np, X, p, q, fixed=True)
        self.assertIn("update_q_likelihood", requested)
        self.assertIn("sqp_q_likelihood", requested)
        for absent in (
            "update_q_likelihood_fp32",
            "update_p_likelihood",
            "sqp_p_likelihood",
            "update_p_likelihood_fp32",
        ):
            self.assertNotIn(absent, requested)
        self.assertTrue(all(k not in D for k in ("map", "sqp", "batch_map", "q_stream", "p_mem")))

    def test_kernel_compiler_caches_and_reuses_main_aux_and_tiled_modules(self):
        calls = {}

        def getFn(name):
            calls.setdefault("names", []).append(name)
            return name

        def rawMod(**kwargs):
            calls["builds"] = calls.get("builds", 0) + 1
            calls.update(kwargs)
            return SimpleNamespace(get_function=getFn)

        cp = SimpleNamespace(
            RawModule=rawMod, cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0))
        )
        names = ("update_q_packed", "packed_loglike")
        with (
            patch.dict(gpu._CUDA_MODULES, {}, clear=True),
            patch.dict(gpu._AUX_KERNELS, {}, clear=True),
        ):
            kern, _ = gpu._compileKernels(cp, 3, 128, names)
            gpu._compileKernels(cp, 3, 128, names)
            self.assertNotIn("name_expressions", calls)
            self.assertEqual(calls["builds"], 1)
            self.assertEqual(calls["names"], 2 * list(names))
            self.assertEqual(tuple(kern), names)

            cp_aux = SimpleNamespace(
                RawModule=MagicMock(return_value=SimpleNamespace(get_function=lambda name: name)),
                cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)),
            )
            for _ in range(2):
                kern, sec = gpu._compileKernels(cp_aux, 3, 128, names, aux=True)
                self.assertEqual(tuple(kern), names)
                self.assertGreaterEqual(sec, 0.0)
            self.assertEqual(cp_aux.RawModule.call_count, 2)
            self.assertNotIn("name_expressions", cp_aux.RawModule.call_args_list[0].kwargs)
            self.assertIn("name_expressions", cp_aux.RawModule.call_args_list[1].kwargs)

            def tagged(tag):
                mod = SimpleNamespace(get_function=lambda name: f"{tag}:{name}")
                return SimpleNamespace(
                    cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)),
                    RawModule=MagicMock(return_value=mod),
                )

            cp1, cp2 = tagged("a"), tagged("b")
            self.assertEqual(gpu._auxKernels(cp1)["blend"], "a:blend")
            self.assertEqual(gpu._auxKernels(cp2)["blend"], "b:blend")
            self.assertEqual(gpu._auxKernels(cp1)["blend"], "a:blend")
            cp1.RawModule.assert_called_once()
            cp2.RawModule.assert_called_once()

            mods = []
            cp_em = SimpleNamespace(
                RawModule=lambda **kw: (
                    mods.append(kw) or SimpleNamespace(get_function=lambda name: (len(mods), name))
                ),
                cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)),
            )
            gpu._compileKernels(cp_em, 10, 64, ("tile_solve",))
            gpu._compileKernels(cp_em, 10, 64, ("update_q_packed_em",))
            self.assertEqual(len(mods), 1)
            gpu._compileKernels(cp_em, 10, 64, ("update_q_likelihood",), gl=True, opt=True)
            self.assertEqual(len(mods), 2)

        def tiledMod(code, **_kw):
            tiled = "void tile_solve(" in code
            return SimpleNamespace(get_function=lambda name: (tiled, name))

        for k, gl, opt in (
            (7, True, True),
            (8, True, True),
            (16, True, True),
            (8, False, False),
            (17, False, False),
            (17, True, False),
        ):
            for reverse in (False, True):
                cp_t = SimpleNamespace(
                    cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)),
                    RawModule=MagicMock(side_effect=tiledMod),
                )
                base = "likelihood_loglike" if gl else "packed_loglike"
                seq = [base] if gl and not opt else [base, "tile_weights", base, "tile_solve"]
                with self.subTest(K=k, gl=gl, opt=opt, reverse=reverse):
                    for kernel in reversed(seq) if reverse else seq:
                        kern, _ = gpu._compileKernels(
                            cp_t, k, gpu._kernelConfiguration(k)[0], [kernel], gl=gl, opt=opt
                        )
                        tiled = (not gl or opt) and (
                            k > 16 or kernel.startswith("tile_") or reverse
                        )
                        self.assertEqual(kern[kernel], (tiled, kernel))
                    self.assertEqual(
                        cp_t.RawModule.call_count,
                        2 if k <= 16 and (not gl or opt) and not reverse else 1,
                    )

    def test_gpu_supervision_compact_storage_and_map_ordering(self):
        y = np.array([1, 0, 3, 2, 0], dtype=np.uint8)
        D = {"np": np, "cp": np, "K": 3}
        gpu._prepareSupervision(D, y)
        self.assertEqual(D["y_idx"].nbytes + D["y_val"].nbytes, gpu._supervisionBytes(np, y))
        self.assertNotIn("y_q", D)

        q0 = np.full((4, 3), 1.0 / 3.0)
        y4 = y[:4]
        D4 = {"np": np, "cp": np, "K": 3}
        gpu._prepareSupervision(D4, y4)
        with patch.object(gpu, "_auxKernels", new=cudaAux):
            gpu._superQ(D4, q0)
        expected = np.random.default_rng(12).random((4, 3))
        kernels.initQ(expected, y4)
        np.testing.assert_array_equal(q0[y4 > 0], expected[y4 > 0])
        np.testing.assert_array_equal(q0[1], np.full(3, 1.0 / 3.0))

        # Resident called map restores supervised Q before updating P
        q, p = Q[:4].copy(), P[:5].copy()
        q_out, p_out, seen = np.empty_like(q), np.empty_like(p), []

        def qMap(_grid, _block, args, shared_mem):
            args[-1][:] = 1.0 / K
            self.assertGreaterEqual(shared_mem, 1)

        def pMap(_grid, _block, args, shared_mem):
            seen.append(args[-2].copy())
            args[-1][:] = args[-3]
            self.assertGreaterEqual(shared_mem, 1)

        D = {
            "np": np,
            "cp": np,
            "K": K,
            "N": 4,
            "M": 5,
            "block": 32,
            "sqp_mem": 256,
            "q_sqp": qMap,
            "q_sqp32": None,
            "p_sqp": pMap,
            "p_sqp32": None,
            "G": np.empty((1, 1), dtype=np.uint8),
            "dims": (5, 4, 1),
        }
        gpu._prepareSupervision(D, y4)
        with patch.object(gpu, "_auxKernels", new=cudaAux):
            gpu._residentMap(D, p, q, p_out, q_out)
        np.testing.assert_array_equal(seen[0][y4 > 0], expected[y4 > 0])
        np.testing.assert_array_equal(q_out[y4 > 0], expected[y4 > 0])

        # Streamed Q map restores supervision
        Ds = {
            "np": np,
            "cp": np,
            "K": K,
            "N": 4,
            "L": 1,
            "dims": (np.int32(4), np.int32(1)),
            "block": 32,
            "stats_mem": 256,
            "q_acc": lambda _g, _b, _a, shared_mem: self.assertGreaterEqual(shared_mem, 1),
            "q_solve": lambda _g, _b, args: args[-1].__setitem__(slice(None), 1.0 / K),
            "g_q": np.empty_like(q),
            "H_q": np.empty((4, K * (K + 1) // 2)),
        }
        gpu._prepareSupervision(Ds, y4)
        tiles = ((0, 5, 5, np.empty((5, 1), dtype=np.uint8)),)
        with (
            patch.object(gpu, "_auxKernels", new=cudaAux),
            patch.object(gpu, "_backendTiles", return_value=iter(tiles)),
        ):
            gpu._streamedQMap(Ds, p, q, q_out)
        np.testing.assert_array_equal(q_out[y4 > 0], expected[y4 > 0])

        # Likelihood resident and streamed SQP finish Q and supervision before P
        p2, q2 = np.full((5, 2), 0.4), np.full((3, 2), 0.5)
        po2, qo2 = np.empty_like(p2), np.empty_like(q2)
        tiles2 = ((0, 2, 2, object()), (2, 5, 3, object()))
        for stream in (False, True):
            calls = []

            def updateQ(_g, _b, args, **_kw):
                calls.append("q")
                args[-1][:] = (0.3, 0.7)

            def superQ(_D, out):
                calls.append("super")
                out[0] = (0.9, 0.1)

            def updateP(_g, _b, args, **_kw):
                calls.append("p")
                self.assertIs(args[-2], qo2)
                np.testing.assert_array_equal(qo2[0], (0.9, 0.1))
                np.testing.assert_array_equal(qo2[1:], np.tile((0.3, 0.7), (2, 1)))

            D2 = {
                "np": np,
                "M": 5,
                "N": 3,
                "block": 32,
                "sqp_mem": 64,
                "stats_mem": 64,
                "G": object(),
                "dims": (np.int32(3),) if stream else (np.int32(5), np.int32(3)),
                "p_sqp": updateP,
                "p_map": updateP,
                "q_sqp": updateQ,
                "q_acc": lambda *_a, **_kw: calls.append("acc"),
                "q_solve": updateQ,
                "g_q": np.empty_like(q2),
                "H_q": np.empty((3, 3)),
            }
            with (
                patch.object(gpu, "_superQ", side_effect=superQ),
                patch.object(gpu, "_backendTiles", side_effect=lambda *_a, **_kw: iter(tiles2)),
            ):
                (gpu._streamedMap if stream else gpu._residentMap)(D2, p2, q2, po2, qo2)
            self.assertEqual(
                calls, ["acc", "acc", "q", "super", "p", "p"] if stream else ["q", "super", "p"]
            )

    def test_gpu_called_projection_and_hybrid_dispatch(self):
        p, q = P[:10].copy(), Q[:8].copy()
        q1, q2, calls = np.empty_like(q), np.empty_like(q), []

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
        self.assertEqual((L, first, calls), (11.0, False, [False, False]))
        D["map"].assert_not_called()

        geno = packGenotypes(G)
        q_nrm = np.full(N, 2.0 * M)
        expected = {"like": -123.0, "iter": 2, "conv": True}
        run = {"iter": 2, "tole": 1e-9, "check": 5, "gpu": True}
        with (
            patch.object(
                functions, "quasi", side_effect=AssertionError("GPU entered CPU EM")
            ) as em,
            patch.object(gpu, "sqpRun", return_value=expected) as mocked,
        ):
            p_copy, q_copy = P.copy(), Q.copy()
            self.assertIs(functions.hybridRun(geno, p_copy, q_copy, q_nrm, None, run), expected)
            em.assert_not_called()
            called = mocked.call_args.args
            self.assertTrue(
                called[0] is geno
                and called[1] is p_copy
                and called[2] is q_copy
                and called[3] is q_nrm
                and called[4] is None
            )

            y = np.resize(np.arange(1, K + 1, dtype=np.uint8), N)
            self.assertIs(functions.hybridRun(geno, P.copy(), Q.copy(), q_nrm, y, run), expected)
            self.assertIs(mocked.call_args.args[4], y)
            self.assertIs(mocked.call_args.kwargs["fixed"], False)

            self.assertIs(
                functions.hybridRun(geno, P.copy(), Q.copy(), q_nrm, None, run, fixed=True),
                expected,
            )
            self.assertIs(mocked.call_args.args[4], None)
            self.assertIs(mocked.call_args.kwargs["fixed"], True)

    def test_entry_cv_dispatches_lazy_folds_to_gpu_fits(self):
        geno = G.copy()
        geno[::23, ::11] = 9
        packed = packGenotypes(geno)
        mapped = packedGenotypes(packed["data"], packed["samples"], mapped=True)
        seen, starts = [], []

        def initialize(X, k, _rng, strict=True, run=None):
            self.assertTrue(callable(run["log"]) and isFoldMasked(X) and k == K and strict is False)
            starts.append(X["fold"])
            return P.copy(), Q.copy()

        def fitCalled(X, P0, Q0, q_nrm, y, run, L0=None, fixed=False):
            self.assertTrue(isFoldMasked(X) and y is None and L0 is None and fixed is False)
            self.assertTrue(run["gpu"] and np.all(q_nrm > 0.0))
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
            patch.object(gpu, "sqpRun", side_effect=fitCalled),
            patch.object(kernels, "devianceFold", side_effect=AssertionError("GPU CV on CPU")),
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
        self.assertEqual((starts, [x[0] for x in seen], res["avg"]), ([0, 1, 2], [0, 1, 2], 0.5))
        self.assertEqual((len({id(x[1]) for x in seen}), len({id(x[2]) for x in seen})), (3, 3))

        # Warm-started likelihood CV passes lazy fold views without CPU materialization
        _, GL, pl, ql = makeLikelihoodFixture(M=36, N=15, K=2)
        q_nrm = np.full(ql.shape[0], 2.0 * pl.shape[0])
        seen.clear()

        def fitGl(X, p, q, nrm, y, run, L0=None, fixed=False):
            self.assertTrue(kernels.isFoldMasked(X) and nrm is q_nrm)
            self.assertTrue(y is None and L0 is None and fixed is False)
            self.assertTrue(run["gpu"] and run["host_fold_nrm"] is False)
            seen.append((X["fold"], p.copy(), q.copy()))
            return {"like": 0.0, "iter": 0, "conv": True, "cv_dev": 1.0, "cv_count": 2}

        with (
            patch.object(gpu, "likelihoodRun", side_effect=fitGl),
            patch.object(kernels, "maskFold", side_effect=AssertionError("Fold on CPU")),
            patch.object(kernels, "devianceFold", side_effect=AssertionError("Scored on CPU")),
            redirect_stdout(StringIO()),
        ):
            res = app.cvRun(
                GL,
                pl,
                ql,
                q_nrm,
                2,
                np.random.default_rng(93),
                {"cv": 3, "iter": 2, "tole": 0.0, "check": 10, "gpu": True},
            )
        self.assertEqual(([x[0] for x in seen], res["avg"]), ([0, 1, 2], 0.5))
        self.assertEqual((len({id(x[1]) for x in seen}), len({id(x[2]) for x in seen})), (3, 3))

    def test_gpu_streaming_tile_iterator_and_prefix_cache(self):
        X = np.arange(42, dtype=np.float32).reshape(7, 3, 2)
        B = cudaEmpty((3, 3, 2), dtype=np.float32)
        bounds, rows = [], []
        for b, e, m, tile in gpu._deviceTiles(B, X, 3):
            bounds.append((b, e, m))
            rows.append(tile.copy())
        self.assertEqual(bounds, [(0, 3, 3), (3, 6, 3), (6, 7, 1)])
        np.testing.assert_array_equal(np.concatenate(rows), X)

        cache = np.arange(18).reshape(6, 3)
        tail = np.arange(18, 30).reshape(4, 3)
        D = {
            "async_tiles": True,
            "cache_rows": 6,
            "cache_ready": True,
            "chunk": 3,
            "G_cache": cache,
            "M": 10,
        }

        def suffix(_, start=0, prefix=0):
            self.assertEqual((start, prefix), (6, 0))
            yield 6, 10, 4, tail

        with patch.object(gpu, "_asyncDeviceTiles", side_effect=suffix):
            got = list(gpu._backendTiles(D))
        self.assertEqual([x[:3] for x in got], [(0, 3, 3), (3, 6, 3), (6, 10, 4)])
        np.testing.assert_array_equal(
            np.concatenate([x[3] for x in got]), np.arange(30).reshape(10, 3)
        )

        D["cache_ready"] = False

        def fill(_, start=0, fill_cache=False):
            self.assertTrue(start == 0 and fill_cache)
            yield 0, 3, 3, cache[:3]

        with patch.object(gpu, "_asyncDeviceTiles", side_effect=fill):
            list(gpu._backendTiles(D))
        self.assertTrue(D["cache_ready"])

        # Complete cache ending on a partial tile yields no uncached suffix
        full_cache = np.arange(30).reshape(10, 3)
        D.update(cache_rows=10, cache_ready=True, chunk=4, G_cache=full_cache)

        def emptyTail(_, start=0, prefix=0):
            self.assertEqual((start, prefix), (10, 0))
            yield from ()

        with patch.object(gpu, "_asyncDeviceTiles", side_effect=emptyTail):
            got = list(gpu._backendTiles(D))
        self.assertEqual([x[:3] for x in got], [(0, 4, 4), (4, 8, 4), (8, 10, 2)])
        np.testing.assert_array_equal(np.concatenate([x[3] for x in got]), full_cache)

    def test_gpu_host_copies_respect_the_requested_threads(self):
        def copy(X, out, b=0):
            nonlocal active, peak
            data = X[b : b + len(out)]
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

        self.enterContext(patch.object(plink, "copyRows", new=copy))
        for n in (1, 2, 16):
            seen, lock = set(), threading.Lock()
            completed, failed = set(), False
            active, peak, blocked = 0, 0, None
            hold, started = threading.Event(), threading.Event()
            X = np.arange(111).reshape(37, 3)
            D = {
                "cp": SimpleNamespace(cuda=SimpleNamespace(get_current_stream=MagicMock)),
                "G_host": X,
                "M": 37,
                "chunk": 17,
                "B": tuple(cudaEmpty((17, 3), X.dtype) for _ in range(2)),
                "B_host": tuple(np.empty((17, 3), X.dtype) for _ in range(2)),
                "copy_stream": MagicMock(),
                "copy_done": (MagicMock(), MagicMock()),
                "compute_done": (MagicMock(), MagicMock()),
                "tile_copied": [False, False],
                "tile_used": [False, False],
            }
            with (
                patch.dict(os.environ, OMP_NUM_THREADS=str(n)),
                patch.object(gpu, "ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool,
            ):
                rows = [tile.copy() for _, _, _, tile in gpu._asyncDeviceTiles(D)]
            self.assertEqual(pool.call_count, int(n > 1))
            if n > 1:
                pool.assert_called_once_with(max_workers=n - 1)
            self.assertLessEqual(len(seen), n)
            self.assertLessEqual(peak, max(1, n - 1))
            self.assertEqual(active, 0)
            if n < 3:
                self.assertEqual(len(seen), 1)
            np.testing.assert_array_equal(np.concatenate(rows), X)
            if n > 1:
                with (
                    patch.dict(os.environ, OMP_NUM_THREADS=str(n)),
                    ThreadPoolExecutor(max_workers=n - 1) as workers,
                ):
                    D["copy_pool"] = workers
                    with patch.object(gpu, "ThreadPoolExecutor") as create:
                        for _ in range(2):
                            rows = [tile.copy() for _, _, _, tile in gpu._asyncDeviceTiles(D)]
                            np.testing.assert_array_equal(np.concatenate(rows), X)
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
                            rows = [tile.copy() for _, _, _, tile in gpu._asyncDeviceTiles(D)]
                            np.testing.assert_array_equal(np.concatenate(rows), X)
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
                self.assertEqual(completed, set(range(0, 51, 6)) | set(range(51, 102, 6)))

    def test_gpu_fold_mask_coordinates_and_counts(self):
        mask, B = MagicMock(), MagicMock()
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
        self.assertEqual((grid, block), ((1,), (256,)))
        self.assertIs(args[0], B)
        self.assertEqual(tuple(int(x) for x in args[1:]), (13, 31, 8, 47, 2, 5, 987654321))

        geno = G[:13, :11].copy()
        geno[::4, ::3] = 9
        packed = packGenotypes(geno)
        rows = ((0, 5, 5, packed["data"][:5]), (5, 13, 8, packed["data"][5:]))
        out = np.empty(11)

        def count(_grid, _block, args, shared_mem):
            blk, _M, n, _L, dst = args
            tmp = np.empty(int(n))
            shared.countPackedRows(blk, tmp, int(n))
            dst += tmp
            self.assertGreaterEqual(shared_mem, 32)

        Dc = {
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
            np.testing.assert_array_equal(gpu._foldCounts(Dc), expected)

    def test_cuda_scope_bounds_pinned_storage_and_cleans_up_after_errors(self):
        for n in (1, 3):
            for fail in (False, True):
                cp, _, _ = fakeCupy(free=64 << 30, total=64 << 30)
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

    def test_cuda_scope_reuses_workers_and_cleans_up_on_error(self):
        cp, mem, pin = fakeCupy(free=0)
        cp.cuda.runtime.deviceSynchronize = MagicMock()
        X, p, q, nrm = _state()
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
                    self.assertEqual(gpu._cudaRun(fit, X, p, q, nrm, None, {}, None, False), 42)
                    self.assertFalse(pool._shutdown)
                cp.cuda.runtime.deviceSynchronize.reset_mock()
                mem.free_all_blocks.reset_mock()
                pin.free_all_blocks.reset_mock()
            self.assertTrue(pool._shutdown)
        cp.cuda.runtime.deviceSynchronize.assert_called_once()
        mem.free_all_blocks.assert_called_once()
        pin.free_all_blocks.assert_called_once()
        self.assertIsNone(gpu._CUDA_SCOPE.get())

        # Unscoped exception cleans up device pools and shuts down worker pool
        cp, mem, pin = fakeCupy(free=0)
        cp.cuda.runtime.deviceSynchronize = MagicMock()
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
            gpu.sqpRun(X, p, q, nrm, None, run)
        mem.free_all_blocks.assert_called_once()
        pin.free_all_blocks.assert_called_once()
        cp.cuda.runtime.deviceSynchronize.assert_called_once()
        self.assertNotIn("_copy_pool", run)
        with self.assertRaisesRegex(RuntimeError, "shutdown"):
            workers[0].submit(lambda: None)

    def test_gpu_mixed_release_preserves_exact_buffers_and_drops_owners(self):
        cp = object()
        drop = ("s32", "w32", "z32", "t32", "p32", "q32", "weights32", "outer32", "cast_outer")
        keep = ("s", "w", "z", "t", "g", "h", "tab", "weights", "outer", "solve")
        cases = (
            (
                "blas",
                "resident",
                10,
                ("p", "q", "s", "w", "z", "t", "weights", "outer", "solve_p"),
                ("tab", "g64", "h64", "q_acc", "solve_q", "solve"),
            ),
            ("tiled", "resident", 32, drop, keep),
            ("tiled", "streamed", 32, drop, keep),
            ("tiled", "streamed", 5, drop, keep),
            ("tiled", "streamed", 16, drop, keep),
        )
        for key, mode, k, drop_keys, keep_keys in cases:
            D = {"cp": cp, "mode": mode, "K": k}
            D[key] = {name: np.empty(1) for name in (*drop_keys, *keep_keys)}
            extra = {}
            if key == "blas":
                D["tiled"] = {name: np.empty(1) for name in ("s", "g", "h", "tab")}
                extra = {name: weakref.ref(val) for name, val in D["tiled"].items()}
            if mode == "streamed" and k <= 16:
                D["g_q"], D["H_q"] = D[key]["g"], D[key]["h"]
                drop_keys = tuple(name for name in D[key] if name not in ("g", "h"))
                keep_keys = ("g", "h")
            dead = [weakref.ref(D[key][name]) for name in drop_keys]
            live = {name: weakref.ref(D[key][name]) for name in keep_keys}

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
                    self.assertEqual(set(D[key]), set(keep_keys))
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
                self.assertIs(D["like_df"], False)
            cleanup.assert_not_called()
            D_df = {"cp": cp, "like_df": {"q": object()}}
            gpu._releaseMixed(D_df)
            self.assertIs(D_df["like_df"], False)
            cleanup.assert_called_once_with(cp, sync=False)

    def test_gpu_final_parameters_share_cpu_output_precision(self):
        p = np.array([[1e-5, 0.123456789123, 0.5], [0.99999, 0.7, 0.3]])
        q = np.array([[0.123456789123, 0.4, 0.476543210877], [1e-5, 0.5, 0.49999]])
        with tempfile.TemporaryDirectory() as dr:
            for fixed in (False, True):
                ph = p.copy() if fixed else np.full_like(p, np.nan)
                qh = np.full_like(q, np.nan)
                dp = SimpleNamespace(get=MagicMock(side_effect=lambda *, out: np.copyto(out, p)))
                dq = SimpleNamespace(get=MagicMock(side_effect=lambda *, out: np.copyto(out, q)))
                save = MagicMock()
                res = gpu._finishCuda(
                    {},
                    ph,
                    qh,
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
                save.assert_called_once_with(ph, qh, res["like"], 3)
                for name, x, host, writer, n in (
                    ("P", p, ph, utils.saveP, 3),
                    ("Q", q, qh, utils.saveQ, 2),
                ):
                    np.testing.assert_array_equal(host, x)
                    for info in (False, True):
                        with self.subTest(fixed=fixed, matrix=name, annotated=info):
                            rows = [tuple(f"id{i}_{j}" for j in range(n)) for i in range(len(x))]
                            paths = [Path(dr) / f"{b}.{name}" for b in ("cpu", "gpu")]
                            for path, a in zip(paths, (x, host)):
                                writer(path, a, rows=iter(rows) if info else None, chunk=1)
                            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())

    def test_validation_and_boundaries_precede_cupy(self):
        with patch.object(gpu, "_loadCupy", side_effect=AssertionError("CuPy loaded")):
            X, p, q, nrm = _state()
            with self.assertRaisesRegex(ValueError, "not mask-aware"):
                gpu.initializeUnsupervised(
                    kernels.foldView(X, 0, 2, 7), 3, np.random.default_rng(1)
                )
            with self.assertRaisesRegex(ValueError, "float64"):
                gpu.sqpRun(
                    X, p.astype(np.float32), q, nrm, None, {"iter": 1, "tole": 0, "check": 1}
                )
            X_bool = {**X, "samples": True}
            with self.assertRaisesRegex(ValueError, "sample count"):
                gpu.initializeUnsupervised(X_bool, 3, np.random.default_rng(1))
            small = packGenotypes(np.ones((2, 53), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "matrix dimensions"):
                gpu.initializeUnsupervised(small, 3, np.random.default_rng(1))
            wide = packGenotypes(np.ones((97, 53), dtype=np.uint8))
            for f in (np.ones(1), np.ones((97, 1)), np.ones(98)):
                with (
                    self.subTest(freq_shape=f.shape),
                    self.assertRaisesRegex(ValueError, "frequencies"),
                ):
                    gpu.initializeUnsupervised({**wide, "freq": f}, 3, np.random.default_rng(1))
            for gl in (False, True):
                for k in (0, 129):
                    data = (
                        kernels.likelihoodData(np.full((8, 5, 3), 1 / 3, np.float32)) if gl else X
                    )
                    pk, qk = np.full((8, k), 0.4), np.full((5, k), 1.0 / max(1, k))
                    fit = gpu.likelihoodRun if gl else gpu.sqpRun
                    with self.subTest(gl=gl, K=k):
                        for fn in (
                            lambda: fit(data, pk, qk, nrm, None, {}),
                            lambda: gpu.bootRun(data, pk, qk, None, np.random.default_rng(7), {}),
                            lambda: gpu.initializeUnsupervised(data, k, np.random.default_rng(7)),
                        ):
                            with self.assertRaisesRegex(ValueError, "K=1..128"):
                                fn()

        X, p, q, nrm = _state()
        bad_p = p.copy()
        bad_p[0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "outside their bounds"):
            gpu._validateInputs(X, bad_p, q, nrm, None)
        bad_q = q.copy()
        bad_q[0, 0] += 2e-10
        with self.assertRaisesRegex(ValueError, "simplex"):
            gpu._validateInputs(X, p, bad_q, nrm, None)
        bad_nrm = nrm.copy()
        bad_nrm[0] += 1.0
        with self.assertRaisesRegex(ValueError, r"within \(0, 2M\]"):
            gpu._validateInputs(X, p, q, bad_nrm, None)
        bad_fold = {**X, "folds": 3, "fold_seed": 17}
        for check in (kernels.validateOptimizerState, gpu._validateInputs):
            with self.assertRaisesRegex(ValueError, "fold metadata is incomplete"):
                check(bad_fold, p, q, nrm, None)

    def test_gpu_blas_maps_reuse_p_and_convert_updated_supervised_q(self):
        p = np.array([[0.2, 0.8], [0.4, 0.6], [0.7, 0.3]])
        q = np.array([[0.25, 0.75], [0.6, 0.4]])
        geno = np.array([[0, 1], [2, 1], [1, 0]])
        po, qo = np.empty_like(p), np.empty_like(q)
        copies, stats = [], []

        def copyto(out, x, **kwargs):
            if out is W["p"] or out is W["q"]:
                copies.append(("p" if out is W["p"] else "q", x.copy()))
            np.copyto(out, x, **kwargs)

        def weights(_grid, _block, args):
            _G, m, n, _stride, m0, n0, s, w = args
            d = geno[m0 : m0 + m, n0 : n0 + n].astype(np.float32)
            h = s.copy()
            s[:] = d / h - (2 - d) / (1 - h)
            w[:] = d / (h * h) + (2 - d) / ((1 - h) * (1 - h))

        def outer(_grid, _block, args):
            _n, x, z = args
            i, j = np.triu_indices(x.shape[1])
            z[:] = x[:, i] * x[:, j]

        def solveQ(_grid, _block, args):
            stats.append((True, args[2].copy(), args[3].copy()))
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
            setPointerMode=lambda *_a: None,
            setMathMode=lambda *_a: None,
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
            "G": geno,
            "dims": (*geno.shape, geno.shape[1]),
            "L": geno.shape[1],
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
            "tile_weights32": weights,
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

        for q_side in (True, False):
            x = p if q_side else qo
            prob = p @ (q if q_side else qo).T
            s = geno / prob - (2 - geno) / (1 - prob)
            w = geno / prob**2 + (2 - geno) / (1 - prob) ** 2
            i, j = np.triu_indices(x.shape[1])
            refs = ((s.T if q_side else s) @ x, (w.T if q_side else w) @ (x[:, i] * x[:, j]))
            for a, ref in enumerate(refs, 1):
                got = np.concatenate([row[a] for row in stats if row[0] == q_side])
                np.testing.assert_allclose(got, ref, atol=2e-5, rtol=2e-6)

        p32, q32 = p.astype(np.float32), qo.astype(np.float32)
        h = p32 @ q32.T
        d = geno.astype(np.float32)
        g = (d / h - (2 - d) / (1 - h)) @ q32
        np.testing.assert_allclose(po, p + 1e-3 * g.astype(np.float64), atol=2e-9, rtol=0)

        p = 0.5 * p + 0.2
        copies.clear()
        gpu._blasMap(D, p, qo, po, False)
        self.assertEqual([name for name, _ in copies], ["p", "q"])
        np.testing.assert_array_equal(W["p"], p.astype(np.float32))
        h = p.astype(np.float32) @ q32.T
        g = (d / h - (2 - d) / (1 - h)) @ q32
        np.testing.assert_allclose(po, p + 1e-3 * g.astype(np.float64), atol=2e-9, rtol=0)

    def test_gpu_high_k_projection_omits_unused_streams(self):
        X = kernels.likelihoodData(np.full((8, 5, 3), 1 / 3, dtype=np.float32))
        p, q = np.full((8, 17), 0.4), np.full((5, 17), 1 / 17)
        for fixed in (True, False):
            cp, _, _ = fakeCupy(array_empty=True)
            cp.cuda.Stream, cp.cuda.Event = MagicMock(), MagicMock()
            with (
                self.subTest(fixed=fixed),
                patch.object(gpu, "_compileKernels", side_effect=_fakeKernels),
            ):
                D = gpu._tiledBackend(cp, np, X, p, q, gl=True, fixed=fixed)
            self.assertNotIn("batch_map", D)
            self.assertIs(D["map_q"], gpu._residentEmQMap)
            if fixed:
                cp.cuda.Stream.assert_not_called()
                cp.cuda.Event.assert_not_called()
                self.assertTrue(all(k not in D for k in ("q_stream", "map_ready", "q_done")))
                self.assertIsNone(D["map"])
            else:
                cp.cuda.Stream.assert_called_once_with(non_blocking=True)
                self.assertEqual(cp.cuda.Event.call_count, 2)
                self.assertTrue(all(k in D for k in ("q_stream", "map_ready", "q_done")))

    def test_gpu_streamed_retry_backoff_oom_and_float64_fallback(self):
        X, p, q, _ = _state(M=4, N=5, K=3)
        cp, _, _ = fakeCupy(free=0)
        seen = []

        def streamed(_cp, _np, _G, _P, _Q, **kw):
            seen.append((kw["max_bytes"], kw["exact"]))
            if kw["max_bytes"] > 2:
                raise MemoryError
            return "streamed"

        with (
            patch.object(defaults, "gpuTileBytes", return_value=8),
            patch.object(gpu, "_prepareOptimizer", side_effect=lambda D, *_a: D),
        ):
            out = gpu._streamedRetry(cp, np, streamed, X, p, q, {}, False, 0)
        self.assertEqual((out, seen), ("streamed", [(8, True), (4, True), (2, True)]))

        # Subfloor retry limit is honored directly by _streamedBackend
        with patch.object(gpu, "_compileKernels", side_effect=_fakeKernels):
            D = gpu._streamedBackend(cp, np, X, p, q, max_bytes=2, exact=True)
        self.assertTrue(D["chunk"] == 1 and D["B"].nbytes == 2)

        # Irreducible OOM reports a clear error
        with (
            patch.object(defaults, "gpuTileBytes", return_value=2),
            self.assertRaisesRegex(ValueError, "one packed genotype marker tile"),
        ):
            gpu._streamedRetry(cp, np, MagicMock(side_effect=MemoryError), X, p, q, {}, False, 0)

        # Retry loop accounts for optimizer OOM
        seen.clear()

        def okStream(_cp, _np, _G, _P, _Q, **kw):
            seen.append(kw["max_bytes"])
            return {"size": kw["max_bytes"]}

        def failOpt(D, *_a):
            if D["size"] > 2:
                raise MemoryError
            return D

        with (
            patch.object(defaults, "gpuTileBytes", return_value=8),
            patch.object(gpu, "_prepareOptimizer", side_effect=failOpt),
        ):
            out = gpu._streamedRetry(cp, np, okStream, X, p, q, {}, False, 0)
        self.assertEqual((out["size"], seen), (2, [8, 4, 2]))

        # Irreducible mixed-precision OOM retries exact float64
        Xm, pm, qm, _ = makeEmFixture("packed", 7, 5, 3)
        row = Xm["data"][0].nbytes
        seen.clear()

        def mixedFail(*_a, **kw):
            seen.append((kw["max_bytes"], kw["mixed"]))
            if kw["mixed"]:
                raise MemoryError
            return {"mixed": False}

        with (
            patch.object(defaults, "gpuTileBytes", return_value=row),
            patch.object(gpu, "_releaseCuda"),
            patch.object(gpu, "_prepareOptimizer", side_effect=lambda D, *_: D),
        ):
            D = gpu._streamedRetry(cp, np, mixedFail, Xm, pm, qm, {}, False, 0, mixed=True)
        self.assertEqual((seen, D["mixed"]), ([(row, True), (row, False)], False))

    def test_gpu_prefetch_memory_bounds_and_fallback(self):
        # Low memory keeps a direct single buffer
        cp, _, _ = fakeCupy(free=0)
        B = np.empty((4, 2), dtype=np.uint8)
        D = dict(
            cp=cp, np=np, B=B, G_host=np.empty_like(B), M=4, N=5, K=3, fixed=False, B_host=None
        )
        gpu._prepareAsyncTiles(D)
        self.assertTrue(D["B"] is B and D["B_host"] is None)
        self.assertTrue(not D.get("async_tiles", False) and "prefetch" not in D)

        # Prefix cache handles exact and partial final tiles
        m, n, k, chunk, total = 10, 5, 3, 4, 4 << 30
        reserve = gpu._optimizerBytes(m, n, k) + max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
        host = np.empty((m, 2), dtype=np.uint8)

        def prepare(space):
            c, _, _ = fakeCupy(free=reserve + space, total=total)
            d = dict(
                cp=c,
                np=np,
                B=np.empty((chunk, 2), dtype=np.uint8),
                G_host=host,
                M=m,
                N=n,
                K=k,
                chunk=chunk,
                fixed=False,
                B_host=None,
            )
            gpu._prepareAsyncTiles(d)
            return d

        full = prepare(host.nbytes)
        self.assertEqual((full["cache_rows"], full["G_cache"].shape), (m, host.shape))
        prefix = prepare(host.nbytes - 1)
        self.assertEqual((prefix["cache_rows"], prefix["G_cache"].shape), (m - 1, (m - 1, 2)))

        # Late failure during async setup restores single buffer and frees pools
        calls = 0

        def failSecond():
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("late CUDA failure")
            return 16 << 30, 16 << 30

        cp, pool, pinned = fakeCupy()
        cp.cuda.runtime.memGetInfo = failSecond
        D = dict(
            cp=cp,
            np=np,
            B=B,
            G_host=np.empty_like(B),
            M=4,
            N=5,
            K=3,
            chunk=4,
            fixed=False,
            B_host=None,
        )
        gpu._prepareAsyncTiles(D)
        self.assertTrue(D["B"] is B and D["B_host"] is None)
        self.assertTrue("prefetch" not in D and "async_tiles" not in D)
        pool.free_all_blocks.assert_called_once()
        pinned.free_all_blocks.assert_called_once()

    def test_gpu_proposal_ties_and_backtracking(self):
        p, q = np.full((1, 2), 0.4), np.full((1, 2), 0.5)
        p1, p2, q1, q2 = np.empty_like(p), np.empty_like(p), np.empty_like(q), np.empty_like(q)

        # Tied likelihood SQP proposal returns control without EM fallback
        def identity(_D, p0, q0, po, qo):
            po[:] = p0
            qo[:] = q0

        D = {"cp": np, "sqp": identity, "likelihood": lambda *_a: 10.0}
        with (
            patch.object(gpu, "_auxKernels", new=cudaAux),
            patch.object(gpu, "_gpuEmProposal", return_value=(11.0, False)) as fallback,
        ):
            out = _likelihoodBacktrackProposal(D, p, q, p1, p2, q1, q2, 10.0, False)
        self.assertEqual(out, (10.0, False))
        fallback.assert_not_called()

        # Excessive likelihood SQP step backtracks monotonically
        def overshoot(_D, _p, q0, po, qo):
            po.fill(1.0)
            qo[:] = q0

        pb, qb = np.zeros((1, 1)), np.ones((1, 1))
        pb1, pb2 = np.empty_like(pb), np.empty_like(pb)
        qb1, qb2 = np.empty_like(qb), np.empty_like(qb)
        Db = {
            "cp": np,
            "sqp": overshoot,
            "likelihood": lambda _D, x, _q: -float(np.sum((x - 0.3) ** 2)),
        }
        with patch.object(gpu, "_auxKernels", new=cudaAux):
            val, first = _likelihoodBacktrackProposal(Db, pb, qb, pb1, pb2, qb1, qb2, -0.09, False)
        self.assertFalse(first)
        np.testing.assert_array_equal(pb2, [[0.5]])
        np.testing.assert_allclose(val, -0.04)

        # Tied ZAL proposal restarts history and scores base map
        scores = iter((10.0, 11.0))
        Dz = {
            "map": lambda _D, _p, _q, po, qo, _m: (po.fill(0.4), qo.fill(0.5)),
            "likelihood": lambda *_a: next(scores),
        }
        Z = {"n": 0}
        with (
            patch.object(gpu, "_zalExtrapolate", return_value=True),
            patch.object(functions, "zalRestart") as restart,
        ):
            out = gpu._sqpProposal(np, Dz, p, q, p1, p2, q1, q2, Z, 10.0, False)
        self.assertEqual(out, (11.0, False))
        restart.assert_called_once_with(Z)

        # Tied QN proposal scores base EM map
        scores = iter((10.0, 11.0))
        Dq = {
            "cp": np,
            "map": lambda _D, _p, _q, po, qo: (po.fill(0.4), qo.fill(0.5)),
            "likelihood": lambda *_a: next(scores),
        }
        with patch.object(gpu, "_qn"):
            out = gpu._gpuEmProposal(Dq, p, q, p1, p2, q1, q2, 10.0, False)
        self.assertEqual(out, (11.0, False))

    def test_gpu_cpu_em_fallback_zeros_statistics(self):
        cp = SimpleNamespace(asnumpy=lambda x: np.array(x, copy=True))
        p = cudaEmpty((2, 2))
        p.fill(0.4)
        q = cudaEmpty((3, 2))
        q.fill(0.5)
        p1, p2 = p.copy(), p.copy()
        q1, q2 = q.copy(), q.copy()

        def quasi(_G, P0, Q0, T, _P1, P2, _Q1, Q2, _y):
            self.assertEqual(np.count_nonzero(T), 0)
            P0[:], Q0[:], P2[:], Q2[:] = 0.45, 0.5, 0.5, 0.5

        D = {"cp": cp, "np": np, "likelihood": lambda _D, px, _qx: float(px.sum())}
        with patch("fastmixture2.functions.quasi", side_effect=quasi):
            out = gpu._cpuEmProposal(D, object(), np.array(p), p, q, p1, p2, q1, q2, 0.0, None)
        self.assertTrue(out[0] == float(p1.sum()) and out[1] is True)

    def test_optional_cache_is_bounded_reserve_safe_and_attempted_once(self):
        for fixed in (False, True):
            for which in ("enabled", "cap", "reserve", "oom"):
                with self.subTest(fixed=fixed, which=which):
                    p, q = np.full((7, 3), 0.4), np.full((5, 3), 1.0 / 3.0)
                    p1, p2 = (None, None) if fixed else (np.empty_like(p), np.empty_like(p))
                    q1, q2 = np.empty_like(q), np.empty_like(q)
                    size = q.nbytes + (0 if fixed else p.nbytes)
                    reserve = defaults.GPU_MEMORY_RESERVE_BYTES
                    free = reserve + size - 1 if which == "reserve" else reserve + size
                    cp, _, _ = fakeCupy(free=free, total=0)
                    cp.empty_like = MagicMock(
                        side_effect=MemoryError if which == "oom" else np.empty_like
                    )
                    cp.cuda.runtime.memGetInfo = MagicMock(return_value=(free, 0))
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
                        patch.object(defaults, "SQP_BLAS_WORKSPACE_BYTES", limit),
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

                    def step(_d, _p, _q, *out):
                        if fixed:
                            out[0].fill(0.2)
                        else:
                            out[0].fill(0.7)
                            out[1].fill(0.2)

                    d["sqp_q" if fixed else "sqp"] = MagicMock(side_effect=step)
                    d["likelihood"] = lambda *_args: 20.0
                    base = (a, b) if which == "saved" else (p1, q1) if which == "current" else None
                    result = _likelihoodBacktrackProposal(
                        d, p, q, p1, p2, q1, q2, 10.0, fixed, base=base
                    )
                    self.assertEqual(result, (20.0, True))
                    self.assertEqual(
                        d["sqp_q" if fixed else "sqp"].call_count, int(which == "none")
                    )
                    self.assertEqual(
                        cp.copyto.call_count, (1 if fixed else 2) if which == "saved" else 0
                    )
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

    def test_called_workspaces_allocate_float32_only_when_enabled(self):
        p17, q17 = np.ones((7, 17)), np.ones((5, 17))
        for mixed in (False, True):
            with patch.object(gpu, "_tiledBackend", return_value={}) as build:
                gpu._residentBackend(None, np, None, p17, q17, mixed=mixed)
            self.assertEqual(build.call_args.kwargs["mixed"], mixed)

        cp, _, _ = fakeCupy(free=15 << 30, total=16 << 30, array_empty=True)
        g = packGenotypes(np.zeros((311, 279), np.uint8))
        for k in (17, 128):
            p, q = np.full((311, k), 0.4), np.full((279, k), 1.0 / k)
            for mixed in (False, True):
                for stream in (False, True):
                    names = []

                    def compile(_cp, _k, _block, kernels, **_kw):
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
                    w = d["tiled"]
                    self.assertEqual("p32" in w, mixed)
                    self.assertEqual("q32" in w, mixed)
                    self.assertEqual("tile_weights32" in names, mixed)
                    self.assertEqual("tile_outer32" in names, mixed)
                    size = sum(a.nbytes for a in w.values() if isinstance(a, np.ndarray))
                    limit = (
                        defaults.GPU_SQP_WORKSPACE_BYTES
                        if stream
                        else defaults.SQP_BLAS_WORKSPACE_BYTES
                    )
                    self.assertLessEqual(size, limit)

    def test_streamed_pair_and_score_reuse_support_float64(self):
        p, q = np.full((6, 2), 0.4), np.full((5, 2), 0.5)
        p1, p2 = np.empty_like(p), np.empty_like(p)
        q1, q2 = np.empty_like(q), np.empty_like(q)
        calls = []

        def pMap(_g, _b, args, shared_mem=0):
            calls.append(("p", shared_mem))
            args[5][:] = args[3] + 0.01

        def qAcc(_g, _b, args, shared_mem=0):
            calls.append(("q", shared_mem))
            args[5][:] += 1.0
            args[6][:] += 2.0

        def qSolve(_g, _b, args):
            calls.append(("solve",))
            args[4][:] = args[1]

        cp, _, _ = fakeCupy(array_empty=True, sum=np.sum)
        D = {
            "cp": cp,
            "np": np,
            "mode": "streamed",
            "M": 6,
            "N": 5,
            "K": 2,
            "dims": (np.int32(5),),
            "block": 128,
            "stats_mem": 256,
            "p_map": pMap,
            "q_acc": qAcc,
            "q_solve": qSolve,
            "g_q": np.empty((5, 2)),
            "H_q": np.empty((5, 3)),
            "L_row": np.ones(6),
            "like": lambda *a, **kw: None,
        }
        tiles = [
            (0, 3, 3, np.zeros((3, 5, 3), np.float32)),
            (3, 6, 3, np.zeros((3, 5, 3), np.float32)),
        ]
        with (
            patch.object(gpu, "_backendTiles", side_effect=lambda _d: iter(tiles)),
            patch.object(gpu, "_scoreRows", return_value=np.float64(-1.0)),
            patch.object(gpu, "_superQ"),
        ):
            self.assertEqual(gpu._streamedScoreQ(D, p, q, mixed=False), -2.0)
            self.assertEqual(D["score_q"], (p, q, False))
            self.assertFalse(gpu._reuseScoreQ(D, p, q, True))
            self.assertEqual(gpu._streamedScoreQ(D, p, q, mixed=False), -2.0)
            calls.clear()
            self.assertTrue(gpu._streamedPair(D, p, q, p1, p2, q1, q2, mixed=False))
        self.assertEqual(
            calls,
            [
                ("solve",),
                ("p", 256),
                ("q", 256),
                ("p", 256),
                ("q", 256),
                ("solve",),
                ("p", 256),
                ("p", 256),
            ],
        )
        D["score_q"] = (p, q, False)
        D["gl"] = True
        D["likelihood"] = lambda *a: -1.0
        D["sqp"] = lambda *a: None
        _likelihoodBacktrackProposal(D, p, q, p1, p2, q1, q2, -2.0, False)
        self.assertNotIn("score_q", D)


### Check tiled workspace caps, Q-span sizing, and memory-mapped advice without CUDA
class WorkspacePlanTest(unittest.TestCase):
    def test_full_q_span_reserves_both_buffers_and_keeps_the_stat_limit(self):
        m, k, r, total, buf = 1_000_000, 32, 17, 16 << 30, 512 << 20
        kp = k * (k + 1) // 2
        scratch = 8 + 16 * r * kp + 16 * r * r
        for n in (126_000, 252_000):
            need = 8 * n * (k + kp)
            for gl in (False, True):
                for fixed in (False, True):
                    for room, cap, supervision in (
                        (need + buf, defaults.GPU_SQP_FULL_STAT_BYTES, 0),
                        (need + buf - 1, defaults.GPU_SQP_FULL_STAT_BYTES, 0),
                        (need + buf, need - 1, 0),
                        (need + buf, 0, 0),
                        (need + buf, defaults.GPU_SQP_FULL_STAT_BYTES, 9 * n),
                    ):
                        reserve = gpu._optimizerBytes(m, n, k, fixed) + supervision
                        reserve += max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
                        free = [reserve + scratch + room]
                        cp = cudaMemory(free, total)
                        D = dict(
                            cp=cp,
                            M=m,
                            N=n,
                            K=k,
                            gl=gl,
                            fixed=fixed,
                            mode="streamed",
                            B=SimpleNamespace(nbytes=buf),
                            supervision_bytes=supervision,
                        )
                        with (
                            self.subTest(N=n, gl=gl, fixed=fixed, room=room, cap=cap),
                            patch.object(defaults, "GPU_SQP_FULL_STAT_BYTES", cap),
                        ):
                            W = gpu._tiledWorkspace(
                                D, dict.fromkeys(_EXACT_TILED_NAMES), mixed=False, rows=r
                            )
                            budget = (
                                min(cap, max(1 << 30, (reserve + room) // 2), max(0, room - buf))
                                if cap > 0
                                else 0
                            )
                            full = need <= budget
                            self.assertEqual(W["qn"] == n, full)
                            limit = (
                                max(defaults.GPU_SQP_STAT_BYTES, budget)
                                if cap > 0
                                else defaults.GPU_SQP_STAT_BYTES
                            )
                            self.assertLessEqual(W["g"].nbytes + W["h"].nbytes, limit)
                            if not full and budget > defaults.GPU_SQP_STAT_BYTES:
                                self.assertEqual(W["qn"], budget // (8 * (k + kp)) // r * r)
                            self.assertGreaterEqual(
                                free[0],
                                reserve
                                + (
                                    buf
                                    if W["qn"] > defaults.GPU_SQP_STAT_BYTES // (8 * (k + kp))
                                    else 0
                                ),
                            )

    def test_full_q_cap_tracks_free_vram_without_spending_reserved_memory(self):
        m, r, buf = 1_000_000, 17, 512 << 20
        for k, n, total, room, full in (
            (32, 400_000, 16 << 30, 5 << 30, False),
            (32, 400_000, 16 << 30, 6 << 30, True),
            (64, 500_000, 40 << 30, 24 << 30, True),
            (128, 500_000, 80 << 30, 70 << 30, True),
            (128, 500_000, 40 << 30, 30 << 30, False),
        ):
            kp = k * (k + 1) // 2
            scratch = 8 + 16 * r * kp + 16 * r * r
            free = [room + scratch]
            cp = cudaMemory(free, total)
            D = dict(
                cp=cp, M=m, N=n, K=k, fixed=False, mode="streamed", B=SimpleNamespace(nbytes=buf)
            )
            with self.subTest(K=k, N=n, total=total, free=room):
                W = gpu._tiledWorkspace(D, dict.fromkeys(_EXACT_TILED_NAMES), mixed=False, rows=r)
                self.assertEqual(W["qn"] == n, full)
                cap = min(defaults.GPU_SQP_FULL_STAT_BYTES, max(1 << 30, room // 2))
                self.assertLessEqual(
                    W["g"].nbytes + W["h"].nbytes, max(defaults.GPU_SQP_STAT_BYTES, cap)
                )
                if not full:
                    self.assertGreater(W["qn"], defaults.GPU_SQP_STAT_BYTES // (8 * (k + kp)))
                reserve = gpu._optimizerBytes(m, n, k, False) + max(
                    defaults.GPU_MEMORY_RESERVE_BYTES, total // 10
                )
                self.assertGreaterEqual(free[0], reserve + buf)

    def test_streamed_workspace_oom_shrinks_q_span_and_projection_skips_optimizer_reserve(self):
        m, n, k, r, total, buf = 1_000_000, 126_000, 32, 17, 16 << 30, 64 << 20
        free = [12 << 30]
        cp = cudaMemory(free, total)
        raw_empty = cp.empty

        def tightEmpty(shape, dtype=np.float64):
            if isinstance(shape, tuple) and shape[0] > 512:
                raise MemoryError("fragmented")
            return raw_empty(shape, dtype)

        cp.empty = tightEmpty
        D = dict(cp=cp, M=m, N=n, K=k, fixed=False, mode="streamed", B=SimpleNamespace(nbytes=buf))
        W = gpu._tiledWorkspace(D, dict.fromkeys(_EXACT_TILED_NAMES), mixed=False, rows=r)
        self.assertGreaterEqual(W["qn"], r)
        self.assertLessEqual(W["qn"], 512)
        self.assertEqual(W["g"].shape[0], W["qn"])

        proj_free = [3 << 30]
        pcp = cudaMemory(proj_free, 16 << 30)
        pcp.cuda.Stream = lambda non_blocking=True: SimpleNamespace()
        pcp.cuda.Event = lambda disable_timing=True: SimpleNamespace()
        pcp.cuda.alloc_pinned_memory = lambda size: bytearray(size)
        B = np.empty((16, 1024), dtype=np.uint8)
        P_ctx = dict(cp=pcp, np=np, M=10_000_000, N=500_000, K=64, fixed=False, B=B)
        gpu._prepareAsyncTiles(P_ctx, cache=False)
        self.assertTrue(P_ctx.get("async_tiles", False))

    def test_fixed_q_products_use_only_spare_workspace(self):
        cp = cudaMemory([64 << 30], 64 << 30)
        raw_empty = cp.empty
        for mode in ("resident", "streamed"):
            for k in (5, 10, 32, 128):
                for n in (317, 400_000, 1_000_000):
                    D = dict(cp=cp, M=1_000_000, N=n, K=k, mode=mode, fixed=False)
                    W = gpu._tiledWorkspace(D, dict.fromkeys(_TILED_NAMES))
                    cap = (
                        defaults.GPU_SQP_WORKSPACE_BYTES
                        if mode == "streamed"
                        else defaults.SQP_BLAS_WORKSPACE_BYTES
                    )
                    size = sum(
                        v.nbytes
                        for name, v in W.items()
                        if hasattr(v, "nbytes") and (name not in ("g", "h") or mode != "streamed")
                    )
                    with self.subTest(mode=mode, K=k, N=n):
                        self.assertLessEqual(size, cap)
                        if "prod" in W:
                            self.assertEqual(W["prod"].nbytes, 4 * n * (k + k * (k + 1) // 2))
                            target = W["prod"].shape

                            def fail(shape, dtype=np.float64):
                                dims = (
                                    (int(shape),)
                                    if isinstance(shape, (int, np.integer))
                                    else tuple(shape)
                                )
                                if dims == target:
                                    raise MemoryError
                                return raw_empty(shape, dtype)

                            with patch.object(cp, "empty", side_effect=fail):
                                fallback = gpu._tiledWorkspace(D, dict.fromkeys(_TILED_NAMES))
                            self.assertNotIn("prod", fallback)
                            self.assertEqual(fallback["qn"], W["qn"])
                        D["fixed"] = True
                        self.assertNotIn(
                            "prod", gpu._tiledWorkspace(D, dict.fromkeys(_TILED_NAMES))
                        )

    def test_tiled_workspace_caps_and_tile_dimensions(self):
        cp = cudaMemory([64 << 30], 64 << 30)
        # Rectangular streamed mixed workspaces remain bounded
        for gl in (False, True):
            for k in (5, 16, 32, 128):
                for n in (317, 500_000):
                    D = dict(cp=cp, M=1_000_000, N=n, K=k, gl=gl, mode="streamed", fixed=False)
                    W = gpu._tiledWorkspace(D, dict.fromkeys(_TILED_NAMES), mixed=True)
                    scratch = sum(
                        v.nbytes
                        for name, v in W.items()
                        if name not in ("g", "h") and hasattr(v, "nbytes")
                    )
                    self.assertLessEqual(scratch, defaults.GPU_SQP_WORKSPACE_BYTES)
                    self.assertLessEqual(W["g"].nbytes + W["h"].nbytes, defaults.GPU_SQP_STAT_BYTES)
                    self.assertEqual(W["s"].shape, (W["m"] * min(n, W["n"]),))
                    if k <= 16 and n == 317:
                        self.assertEqual(W["m"], 8192)

        # High-K mixed workspaces are independent of N at biobank scale
        for k in (17, 24, 32, 56, 57, 64, 128):
            shapes = []
            for n in (500_000, 1_000_000):
                D = dict(cp=cp, M=1_000_000, N=n, K=k, mode="streamed", fixed=False)
                W = gpu._tiledWorkspace(D, dict.fromkeys(_TILED_NAMES), mixed=True)
                self.assertLessEqual(W["g"].nbytes + W["h"].nbytes, defaults.GPU_SQP_STAT_BYTES)
                scratch = sum(
                    v.nbytes
                    for name, v in W.items()
                    if name not in ("g", "h") and hasattr(v, "nbytes")
                )
                self.assertLessEqual(scratch, defaults.GPU_SQP_WORKSPACE_BYTES)
                self.assertEqual(W["h"].dtype, np.float64)
                self.assertEqual(W["tab"].shape, (1,) if k <= 74 else (W["n"], k + 2, k + 2))
                n_eff = W.get("n32", W["n"])
                self.assertEqual(W["s"].shape, (W["m"] * W["n"],))
                self.assertEqual(W["s32"].shape, (W["m"] * n_eff,))
                self.assertEqual("n32" in W, 30 <= k <= 56)
                if 24 <= k <= 56:
                    self.assertEqual(W["m"] * n_eff, 1024 * 4096)
                self.assertLess(W["qn"], n)
                shapes.append((W["g"].shape, W["h"].shape))
            self.assertEqual(*shapes)

        # Resident, bootstrap, and exact streamed workspaces match tile expectations
        for k in (17, 32, 64, 96, 100, 128):
            for gl in (False, True):
                D = {"cp": cp, "M": 1_000_000, "N": 500_000, "K": k, "gl": gl}
                W = gpu._tiledWorkspace(D, dict.fromkeys(_TILED_NAMES))
                with self.subTest(resident_k=k, gl=gl):
                    size = sum(x.nbytes for x in W.values() if hasattr(x, "nbytes"))
                    self.assertLessEqual(size, defaults.SQP_BLAS_WORKSPACE_BYTES)
                    self.assertLessEqual(W["m"], 1024)
                    self.assertLessEqual(W["n"], 1024)
                    self.assertEqual((W["s32"].dtype, W["h"].dtype), (np.float32, np.float64))
                    self.assertEqual(gpu._kernelConfiguration(k), (128, 0, 1024))
                if k in (64, 100, 128):
                    for mode in (None, "resident"):
                        Dm = dict(cp=cp, M=1_000_000, N=500_000, K=k, gl=gl)
                        if mode is not None:
                            Dm["mode"] = mode
                        Wm = gpu._tiledWorkspace(Dm, dict.fromkeys(_EXACT_TILED_NAMES), mixed=False)
                        expected = {64: 512, 100: 256 if gl else 128, 128: 128}[k]
                        self.assertEqual((Wm["n"], Wm["qn"]), (expected, expected))
                        self.assertEqual((Wm["g"].shape[0], Wm["h"].shape[0]), (expected, expected))
                        self.assertNotIn("s32", Wm)

        # Exact streamed Q-span stays bounded under explicit stat cap
        cap = 128 << 20
        with patch.object(defaults, "GPU_SQP_STAT_BYTES", cap):
            for k in (32, 64, 128):
                for gl in (False, True):
                    shape = None
                    for n in (500_000, 1_000_000):
                        D = dict(cp=cp, M=1_000_000, N=n, K=k, gl=gl, mode="streamed", fixed=False)
                        W = gpu._tiledWorkspace(D, dict.fromkeys(_EXACT_TILED_NAMES), mixed=False)
                        self.assertLessEqual(W["g"].nbytes + W["h"].nbytes, cap)
                        self.assertTrue(W["n"] < W["qn"] < n and W["qn"] % W["n"] == 0)
                        self.assertEqual(W["g"].shape, (W["qn"], k))
                        self.assertEqual(W["h"].shape, (W["qn"], k * (k + 1) // 2))
                        self.assertNotIn("s32", W)
                        if shape is not None:
                            self.assertEqual(W["g"].shape, shape)
                        shape = W["g"].shape

        # Small streamed sample count keeps marker-side statistics storage
        D_small = dict(cp=cp, M=151, N=7, K=128, mode="streamed", fixed=False)
        W_small = gpu._tiledWorkspace(D_small, dict.fromkeys(_EXACT_TILED_NAMES), mixed=False)
        self.assertEqual(W_small["qn"], 7)
        self.assertLess(W_small["qn"], W_small["n"])
        self.assertEqual(
            (W_small["g"].shape[0], W_small["h"].shape[0]), (W_small["n"], W_small["n"])
        )
        self.assertGreaterEqual(W_small["g"].shape[0], W_small["m"])

    def test_mixed_tiles_reuse_native_float64_statistics(self):
        cp, _, _ = fakeCupy()
        for k in (4, 5, 10, 16):
            g, h = np.empty((137, k)), np.empty((137, k * (k + 1) // 2))
            D = dict(cp=cp, M=139, N=137, K=k, mode="streamed", fixed=False, g_q=g, H_q=h)
            kern = dict.fromkeys(_TILED_NAMES)
            full = gpu._tiledWorkspace(D, kern, mixed=True, rows=17)
            for key in ("tile_weights", "tile_outer"):
                kern.pop(key)
            W = gpu._tiledWorkspace(D, kern, mixed=True, rows=17, fp64=False)
            self.assertIs(W["g"], g)
            self.assertIs(W["h"], h)
            self.assertEqual((W["qn"], W["q32"].shape, W["p32"].shape), (137, (17, k), (17, k)))
            self.assertEqual((W["m"], W["n"]), (full["m"], full["n"]))
            self.assertEqual((W["tab"].dtype, W["g"].dtype, W["h"].dtype), (np.float64,) * 3)
            self.assertEqual(set(full) - set(W), {"s", "w", "z", "t", "weights", "outer"})
            sizes = [
                sum(
                    v.nbytes
                    for name, v in w.items()
                    if name not in ("g", "h") and hasattr(v, "nbytes")
                )
                for w in (full, W)
            ]
            self.assertEqual(sizes[0] - sizes[1], 16 * (17 * 17 + 17 * k * (k + 1) // 2))

    def test_streamed_exact_tiles_and_q_span_reserve_headroom(self):
        m, n, total = 1_000_000, 500_000, 16 << 30
        reserve_base = max(defaults.GPU_MEMORY_RESERVE_BYTES, total // 10)
        supervision = 9 * n

        # Q-span headroom reservation at K=128
        k, cap = 128, 128 << 20
        kp = k * (k + 1) // 2
        with patch.object(defaults, "GPU_SQP_STAT_BYTES", cap):
            for gl in (False, True):
                r0 = gpu._tiledRows(m, n, k, not gl)
                r1 = gpu._tiledRows(m, n, k, not gl, defaults.GPU_SQP_WORKSPACE_BYTES)
                row = 8 * r0 * (k + kp)
                scratch = 8 * r0 * ((k + 2) ** 2 + 2 * kp) + 16 * r0 * r0
                qn_cap = cap // (8 * (k + kp)) // r1 * r1
                self.assertGreater(r1, r0)
                for fixed in (False, True):
                    work = gpu._optimizerBytes(m, n, k, fixed)
                    for space, r, qn in (
                        (scratch, r0, r0),
                        (scratch + 2 * row - 1, r0, r0),
                        (scratch + 4 * row, r0, 4 * r0),
                        (defaults.GPU_SQP_WORKSPACE_BYTES + cap, r1, qn_cap),
                    ):
                        free = [work + supervision + reserve_base + space]
                        cp = cudaMemory(free, total)
                        D = dict(
                            cp=cp,
                            M=m,
                            N=n,
                            K=k,
                            gl=gl,
                            mode="streamed",
                            fixed=fixed,
                            supervision_bytes=supervision,
                        )
                        W = gpu._tiledWorkspace(D, dict.fromkeys(_EXACT_TILED_NAMES), mixed=False)
                        with self.subTest(gl=gl, fixed=fixed, space=space):
                            self.assertEqual(
                                (W["n"], W["qn"], W["g"].shape[0], W["h"].shape[0]), (r, qn, qn, qn)
                            )
                            self.assertGreaterEqual(
                                free[0], work + supervision + reserve_base - 8 * r * (k + kp)
                            )

        # Exact tiles grow only when both workspace and stat caps fit
        both = defaults.GPU_SQP_WORKSPACE_BYTES + defaults.GPU_SQP_STAT_BYTES
        for k in (32, 64, 100):
            kp = k * (k + 1) // 2
            native = {32: 1024, 64: 512, 100: 128}[k]
            padded = {32: 1024, 64: 1024, 100: 256}[k]
            exact = {32: 2048, 64: 1024, 100: 512}[k]
            for fixed in (False, True):
                reserve = gpu._optimizerBytes(m, n, k, fixed) + supervision + reserve_base
                for space, r in (
                    (defaults.SQP_BLAS_WORKSPACE_BYTES, native),
                    (both - 1, padded),
                    (both, exact),
                ):
                    free = [reserve + space]
                    cp = cudaMemory(free, total)
                    D = dict(
                        cp=cp,
                        M=m,
                        N=n,
                        K=k,
                        mode="streamed",
                        fixed=fixed,
                        supervision_bytes=supervision,
                    )
                    W = gpu._tiledWorkspace(D, dict.fromkeys(_EXACT_TILED_NAMES), mixed=False)
                    with self.subTest(grow_k=k, fixed=fixed, space=space):
                        self.assertEqual((W["m"], W["n"]), (r, r))
                        self.assertFalse(any(name.endswith("32") for name in W))
                        scratch = sum(
                            x.nbytes
                            for name, x in W.items()
                            if name not in ("g", "h") and hasattr(x, "nbytes")
                        )
                        limit = min(
                            defaults.GPU_SQP_WORKSPACE_BYTES,
                            max(defaults.SQP_BLAS_WORKSPACE_BYTES, space),
                        )
                        self.assertLessEqual(scratch, limit)
                        qn = (
                            min(defaults.GPU_SQP_STAT_BYTES, space - scratch)
                            // (8 * (k + kp))
                            // r
                            * r
                        )
                        self.assertEqual(
                            (W["qn"], W["g"].shape, W["h"].shape), (qn, (qn, k), (qn, kp))
                        )
                        self.assertLessEqual(
                            W["g"].nbytes + W["h"].nbytes, defaults.GPU_SQP_STAT_BYTES
                        )
                        self.assertGreaterEqual(free[0], reserve)

    def test_wide_tableaux_respect_device_shared_memory_limits(self):
        attr = {}
        cp, _, _ = fakeCupy()
        cp.cuda.Device = lambda: SimpleNamespace(attributes=attr)
        D = {"cp": cp, "np": np, "M": 2, "N": 2}
        for k, cap, shared_ok in (
            (96, 99, True),
            (97, 99, False),
            (128, 136, False),
            (128, 163, True),
            (128, 227, True),
        ):
            with self.subTest(K=k, cap=cap):
                D["K"] = k
                attr["MaxSharedMemoryPerBlockOptin"] = cap << 10
                solve = Mock(shared_size_bytes=4304, max_dynamic_shared_size_bytes=0)
                kern = {"tile_solve": solve, "tile_outer": None, "tile_weights": None}
                W = D["tiled"] = gpu._tiledWorkspace(D, kern, mixed=False)
                size = 8 * (k + 2) ** 2 if shared_ok else 0
                self.assertEqual(solve.max_dynamic_shared_size_bytes, size)
                x = np.empty((2, k))
                gpu._tiledSolve(D, x, x, True, W["g"], W["h"])
                self.assertEqual(solve.call_args.kwargs["shared_mem"], size)
                if shared_ok:
                    self.assertEqual(W["tab"], np.uint64(0))
                else:
                    self.assertEqual(W["tab"].shape, (2, k + 2, k + 2))

        big = cudaMemory([64 << 30], 64 << 30)
        big.cuda.Device = cp.cuda.Device
        for k, off, on, small, wide in (
            (96, 0, 99, 256, 512),
            (100, 99, 227, 256, 512),
            (128, 136, 227, 128, 256),
        ):
            for cap, rows in ((off, small), (on, wide)):
                with self.subTest(K=k, cap=cap, large=True):
                    attr["MaxSharedMemoryPerBlockOptin"] = cap << 10
                    solve = Mock(shared_size_bytes=4304, max_dynamic_shared_size_bytes=0)
                    kern = {"tile_solve": solve, "tile_outer": None, "tile_weights": None}
                    W = gpu._tiledWorkspace(
                        {"cp": big, "np": np, "M": 1_000_000, "N": 500_000, "K": k, "gl": True},
                        kern,
                        mixed=False,
                    )
                    self.assertEqual(W["n"], rows)
                    size = sum(
                        x.nbytes
                        for name, x in W.items()
                        if name != "solve" and hasattr(x, "nbytes")
                    )
                    self.assertLessEqual(size, defaults.SQP_BLAS_WORKSPACE_BYTES)

    def test_gl_mixed_and_exact_workspaces_share_budget_and_wide_route(self):
        cp = cudaMemory([64 << 30], 64 << 30)
        names = (
            "likelihood_weights32",
            "add_stats32",
            "outer32",
            "accumulate_q_sqp_likelihood",
            "solve_q_statistics",
            "solve_p_statistics",
            "tile_weights",
            "tile_outer",
            "tile_solve",
        )
        for k in range(8, 17):
            for m, n in (
                (1, 1),
                (23, 11),
                (37567, 73),
                (32768, 170),
                (32768, 330),
                (32768, 512),
                (1000000, 1),
                (1000000, 317),
                (1000000, 1024),
            ):
                with self.subTest(K=k, M=m, N=n):
                    D = dict(
                        cp=cp,
                        M=m,
                        N=n,
                        K=k,
                        gl=True,
                        mode="resident",
                        P=cp.empty((m, k), np.float64),
                        Q=cp.empty((n, k), np.float64),
                    )
                    a = gpu._blasWorkspace(D, dict.fromkeys(names))
                    b = gpu._tiledWorkspace(D, dict.fromkeys(names), mixed=False)
                    x = sum(a[key].nbytes for key in ("s", "w", "z", "t", "g64", "h64"))
                    y = sum(v.nbytes for v in b.values() if hasattr(v, "nbytes"))
                    extra = 4 * max(a["m"], a["n"]) * (k + k * (k + 1) // 2)
                    self.assertLessEqual(x + y + extra, defaults.SQP_BLAS_WORKSPACE_BYTES)
                    self.assertEqual(a["p"].nbytes + a["q"].nbytes, 4 * k * (m + n))
                    self.assertFalse(any(key.endswith("32") for key in b))
                    r = gpu._tiledRows(
                        m, n, k, fp32=False, limit=defaults.SQP_BLAS_WORKSPACE_BYTES // 2
                    )
                    self.assertEqual((b["m"], b["n"]), (min(m, r), r))

        cp_arr, _, _ = fakeCupy(array_empty=True)
        for n in (1024, 1025, 4096):
            for k in (8, 16):
                for fixed in (False, True):
                    p, q = np.full((23, k), 0.4), np.full((n, k), 1 / k)
                    X = kernels.likelihoodData(np.full((23, n, 3), 1 / 3, np.float32))
                    tile = not fixed and n <= 1024
                    with (
                        self.subTest(wide_k=k, N=n, fixed=fixed),
                        patch.object(gpu, "_compileKernels", side_effect=_fakeKernels),
                        patch.object(gpu, "_blasWorkspace", return_value={}) as rect,
                        patch.object(gpu, "_tiledWorkspace", return_value={}) as coop,
                    ):
                        D = gpu._likelihoodResidentBackend(
                            cp_arr, np, X, p, q, fixed=fixed, mixed=True
                        )
                    self.assertEqual("tiled" in D, tile)
                    self.assertFalse(rect.call_args.kwargs)
                    self.assertEqual(coop.call_count, int(tile))
                    if tile:
                        self.assertFalse(coop.call_args.kwargs["mixed"])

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
                        plink.mappedAdvice(X, np, "MADV_SEQUENTIAL")
                    else:
                        X = np.array(X, copy=True)
                        X.flags.writeable = False
                        plink.mappedAdvice(X, np, "MADV_SEQUENTIAL")
                        with patch.object(mmap, "MADV_SEQUENTIAL", None, create=True):
                            plink.mappedAdvice(np.asarray(src), np, "MADV_SEQUENTIAL")
                    advice.assert_not_called()

            src = np.load(pth, mmap_mode="r")
            D = {"np": np, "G_host": np.asarray(src), "B": object(), "chunk": 3}
            advice = Mock(side_effect=OSError("advice unavailable"))
            constants = SimpleNamespace(MADV_SEQUENTIAL=2, MADV_NORMAL=0)
            with (
                patch.object(src, "_mmap", SimpleNamespace(madvise=advice)),
                patch.object(plink, "mmap", constants),
                patch.object(gpu, "_deviceTiles", side_effect=RuntimeError("transfer failed")),
                self.assertRaisesRegex(RuntimeError, "transfer failed"),
            ):
                next(gpu._backendTiles(D))
            self.assertEqual(advice.call_args_list, [call(2), call(0)])


### Check lazy CUDA EM setup, stream ordering, and CPU fallback without CUDA
class EmPlanTest(unittest.TestCase):
    def test_setup_shares_kernels_and_omits_unused_projection_state(self):
        cp, _, _ = fakeCupy()
        for k in (5, 17, 128):
            for gl in (False, True):
                for mode in ("resident", "streamed"):
                    for fixed in (False, True):
                        D = {
                            "cp": cp,
                            "K": k,
                            "block": 128,
                            "gl": gl,
                            "mode": mode,
                            "M": 10_000,
                            "N": 1000,
                        }
                        sfx = "likelihood" if gl else "packed_em"
                        q_name = ("update_q_" if mode == "resident" else "accumulate_q_") + sfx
                        p_name = "update_p_" + sfx
                        kern = {name: object() for name in (q_name, p_name, "solve_q_em")}
                        with (
                            self.subTest(K=k, gl=gl, mode=mode, fixed=fixed),
                            patch.object(gpu, "_compileKernels") as compile,
                        ):
                            E = gpu._emBackend(D, fixed, kern)
                            compile.assert_not_called()
                            if k > 16:
                                self.assertIs(E["map_q"], gpu._blasEmQMap)
                                self.assertEqual(set(E), {"map_q"} if fixed else {"map", "map_q"})
                                if not fixed:
                                    self.assertIs(E["map"], gpu._blasEmMap)
                                continue
                            self.assertEqual(E["q_mem"], k * 128 * 8)
                            self.assertEqual("map" in E, not fixed)
                            self.assertEqual("p_mem" in E, not fixed)
                            self.assertEqual("q_stream" in E, mode == "resident" and not fixed)
                            if mode == "resident":
                                self.assertIs(E["q_map"], kern[q_name])
                                self.assertIs(E["map_q"], gpu._residentEmQMap)
                            else:
                                self.assertIs(E["q_em"], kern[q_name])
                                self.assertIs(E["q_em_solve"], kern["solve_q_em"])
                                self.assertIs(E["map_q"], gpu._streamedEmQMap)
                            if not fixed:
                                self.assertEqual(E["p_mem"], 2 * E["q_mem"])
                                self.assertIs(
                                    E["p_map" if mode == "resident" else "p_em"], kern[p_name]
                                )

    def test_exact_em_workspace_is_bounded_at_sample_shards(self):
        for m, n, k in ((139, 137, 17), (1_000_000, 400_000, 32), (1_000_000, 400_000, 128)):
            for fixed in (False, True):
                with (
                    self.subTest(M=m, N=n, K=k, fixed=fixed),
                    patch.object(gpu, "_compileKernels", return_value=({}, 0.0)) as compile,
                ):
                    D = {
                        "cp": cudaMemory([64 << 30], 64 << 30),
                        "M": m,
                        "N": n,
                        "K": k,
                        "block": 128,
                        "fixed": fixed,
                    }
                    W = gpu._emWorkspace(D)
                size = sum(x.nbytes for x in W.values() if hasattr(x, "nbytes"))
                self.assertLessEqual(size, defaults.SQP_BLAS_WORKSPACE_BYTES)
                self.assertLessEqual(W["n"], min(n, 4096))
                self.assertLessEqual(W["m"], min(m, 2048))
                keys = {"pa", "pb", "ta", "tb"}
                self.assertEqual(keys & W.keys(), set() if fixed else keys)
                self.assertEqual("em_tile_p" in compile.call_args.args[3], not fixed)

    def test_device_rescue_reuses_setup_and_falls_back_on_oom(self):
        cp, _, _ = fakeCupy()
        args = tuple(object() for _ in range(10))
        for mode in ("resident", "streamed"):
            for gl in (False, True):
                D, E = {"cp": cp, "mode": mode, "gl": gl}, {}
                with (
                    self.subTest(reuse=True, mode=mode, gl=gl),
                    patch.object(gpu, "_emBackend", return_value=E) as setup,
                    patch.object(gpu, "_gpuEmProposal", return_value=(1.0, True)) as device,
                    patch.object(gpu, "_cpuEmProposal") as cpu,
                ):
                    for _ in range(2):
                        self.assertEqual(gpu._emProposal(D, *args, fixed=True), (1.0, True))
                    if gl:
                        setup.assert_not_called()
                        self.assertNotIn("em", D)
                    else:
                        setup.assert_called_once_with(D, True)
                        self.assertIs(D["em"], E)
                    self.assertEqual(device.call_count, 2)
                    cpu.assert_not_called()

            for gl, setup_fails in ((False, False), (False, True), (True, False)):
                D = {"cp": cp, "mode": mode, "gl": gl, "em_blas": object()}
                with (
                    self.subTest(oom=True, mode=mode, gl=gl, setup_fails=setup_fails),
                    patch.object(
                        gpu,
                        "_emBackend",
                        side_effect=MemoryError if setup_fails else None,
                        return_value={},
                    ),
                    patch.object(gpu, "_gpuEmProposal", side_effect=MemoryError),
                    patch.object(gpu, "_cpuEmProposal", return_value=(1.0, False)) as cpu,
                    patch.object(gpu, "_releaseCuda") as release,
                ):
                    self.assertEqual(gpu._emProposal(D, *args), (1.0, False))
                    self.assertNotIn("em", D)
                    self.assertNotIn("em_blas", D)
                    cpu.assert_called_once_with(D, *args, False, 0.0)
                    release.assert_called_once_with(cp)

    def test_em_stream_ordering_and_output_buffer_reuse(self):
        # Resident EM pair orders independent Q and P streams via events
        log = []

        def stream(name):
            x = MagicMock()
            x.name = name
            x.wait_event.side_effect = lambda ev: log.append((name, "wait", ev.name))
            x.__enter__.side_effect = lambda: log.append((name, "enter"))
            x.__exit__.side_effect = lambda *_: log.append((name, "exit"))
            return x

        def event(name):
            return SimpleNamespace(name=name, record=lambda x: log.append((name, "record", x.name)))

        cur, q_stream = stream("current"), stream("q")
        cp = SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: cur))
        D = {
            "cp": cp,
            "M": 11,
            "N": 7,
            "G": "gl",
            "dims": (11, 7),
            "block": 32,
            "p_map": lambda g, b, a, shared_mem: log.append(("p", g, b, a, shared_mem)),
            "q_map": lambda g, b, a, shared_mem: log.append(("q", g, b, a, shared_mem)),
            "p_mem": 64,
            "q_mem": 32,
            "q_stream": q_stream,
            "map_ready": event("ready"),
            "q_done": event("done"),
        }
        gpu._residentEmMap(D, "p", "q", "po", "qo")
        self.assertEqual(
            log,
            [
                ("ready", "record", "current"),
                ("q", "wait", "ready"),
                ("q", "enter"),
                ("q", (7,), (32,), ("gl", 11, 7, "p", "q", "qo"), 32),
                ("done", "record", "q"),
                ("q", "exit"),
                ("p", (11,), (32,), ("gl", 11, 7, "p", "q", "po"), 64),
                ("current", "wait", "done"),
            ],
        )

        # Streamed EM maps share one tile loop and accumulate directly into output buffer
        calls = []
        tiles = ((0, 2, 2, object()), (2, 5, 3, object()))
        Ds = {
            "np": np,
            "M": 5,
            "N": 3,
            "block": 32,
            "q_mem": 64,
            "p_mem": 96,
            "dims": (np.int32(3),),
            "g_q": np.empty((3, 2)),
            "q_em": lambda _g, _b, a, shared_mem: calls.append(("q", int(a[1]), shared_mem)),
            "p_em": lambda _g, _b, a, shared_mem: calls.append(("p", int(a[1]), shared_mem)),
            "q_em_solve": lambda _g, _b, _a: calls.append(("solve",)),
        }
        p, q = np.empty((5, 2)), np.empty((3, 2))
        po, qo = np.empty_like(p), np.empty_like(q)
        with patch.object(gpu, "_backendTiles", return_value=iter(tiles)):
            gpu._streamedEmMap(Ds, p, q, po, qo)
        self.assertEqual(
            calls, [("q", 2, 64), ("p", 2, 96), ("q", 3, 64), ("p", 3, 96), ("solve",)]
        )
        calls.clear()
        with patch.object(gpu, "_backendTiles", return_value=iter(tiles)):
            gpu._streamedEmQMap(Ds, p, q, qo)
        self.assertEqual(calls, [("q", 2, 64), ("q", 3, 64), ("solve",)])

        q5 = np.full((3, 5), 0.2)
        out5, seen = np.empty_like(q5), []

        def acc(_g, _b, args, shared_mem=0):
            self.assertIs(args[-1], out5)
            out5[:] += 1
            seen.append("tile")

        def solve(_g, _b, args):
            self.assertTrue(args[-1] is out5 and args[-2] is out5 and args[-3] is q5)
            self.assertEqual(seen, ["tile", "tile"])
            np.testing.assert_array_equal(out5, 2)
            out5[:] = q5

        Dq = {
            "np": np,
            "N": 3,
            "block": 32,
            "dims": (3, 1),
            "em": {"q_mem": 64, "q_em": acc, "q_em_solve": solve},
        }
        with patch.object(
            gpu, "_backendTiles", return_value=iter(((0, 1, 1, object()), (1, 2, 1, object())))
        ):
            gpu._streamedEmQMap(Dq, np.full((2, 5), 0.5), q5, out5)
        np.testing.assert_array_equal(out5, q5)


### Check SVD caching, tile bounds, and subset initialization planning without CUDA
class InitPlanTest(unittest.TestCase):
    def test_gpu_eig_svd_rejects_selected_rank_deficiency(self):
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            gpu._eigSVD(np, np.ones((8, 3), dtype=np.float32), 2)

    def test_gpu_svd_tiles_bound_marker_and_projection_storage(self):
        m, n, k = 7, 257, 3
        X_called = _state(m, n, k)[0]
        X_gl = kernels.likelihoodData(np.full((m, n, 3), 1.0 / 3.0, dtype=np.float32))
        kern = dict.fromkeys(
            ("decode_centered_packed", "center_likelihood", "estimate_likelihood_freq")
        )
        for X in (X_called, X_gl):
            gl = kernels.isLikelihood(X)
            width = (16 if gl else 4) * n
            for rows in (3, 11):
                with (
                    self.subTest(gl=gl, rows=rows),
                    patch.object(gpu, "_auxKernels", return_value=kern),
                ):
                    T = gpu._svdTiles(np, np, X, None, k, rows * width)
                got = min(m, rows)
                self.assertEqual(
                    (T["chunk"], T["B"].shape[0], T["X"].shape, T["f"].shape),
                    (got, got, (got, n), (got,)),
                )

        # Projection SVD tiles size by packed row width rather than dense float32 width
        mp, np_, kp = 10_000, 400_000, 8
        L = (np_ + 3) // 4
        Gp = {
            "data": SimpleNamespace(shape=(mp, L), dtype=np.uint8, nbytes=mp * L),
            "samples": np_,
            "likelihoods": False,
            "mapped": True,
        }
        cp = cudaMemory([64 << 30], 64 << 30)
        with patch.object(gpu, "_auxKernels", return_value=kern):
            T_dense = gpu._svdTiles(cp, np, Gp, None, kp, 256 << 20, project=False)
            T_proj = gpu._svdTiles(cp, np, Gp, None, kp, 256 << 20, project=True)
            self.assertEqual(gpu._svdTiles(cp, np, Gp, None, 14, 256 << 20)["block"], 128)
        self.assertIsNotNone(T_dense["X"])
        self.assertIsNone(T_proj["X"])
        self.assertEqual(T_dense["chunk"], (256 << 20) // (4 * np_))
        self.assertEqual(T_proj["chunk"], (256 << 20) // L)
        self.assertGreaterEqual(T_proj["chunk"], 15 * T_dense["chunk"])
        self.assertEqual(T_dense["block"], 128)

        # Fused SVD tile allocation follows effective rank K=54 (width 64) vs K=55 (width 65)
        kern_f = {
            **kern,
            "packed_xq_8": object(),
            **{f"packed_xq_{bk}": object() for bk in gpu._FUSED_BKS},
            **{f"packed_xta_{bk}": object() for bk in gpu._FUSED_BKS},
        }
        with patch.object(gpu, "_auxKernels", return_value=kern_f):
            T_fused = gpu._svdTiles(cp, np, Gp, None, 54, 256 << 20)
            T_wide = gpu._svdTiles(cp, np, Gp, None, 55, 256 << 20)
        self.assertIsNone(T_fused["X"])
        self.assertIsNotNone(T_wide["X"])

    def test_gpu_svd_releases_tiles_and_cached_workspace(self):
        m, n, k = 8, 5, 3
        X_called, p0, q0, _ = _state(m, n, k)
        X_gl = kernels.likelihoodData(np.full((m, n, 3), 1.0 / 3.0, dtype=np.float32))
        for X in (X_called, X_gl):
            for sub in (4, m):
                refs = []

                def tiles(*_args):
                    a = np.empty((3, n), dtype=np.float32)
                    refs.append(weakref.ref(a))
                    return {"X": a}

                def randSvd(*_args):
                    self.assertIsNotNone(refs[0]())
                    return np.ones((sub, k - 1)), np.ones(k - 1), np.ones((n, k - 1))

                def project(*_args):
                    self.assertIsNotNone(refs[0]())
                    return np.ones((m, k - 1))

                def als(*_args, **_kw):
                    self.assertIsNone(refs[0]())
                    return p0, q0

                with (
                    self.subTest(gl=kernels.isLikelihood(X), markers=sub),
                    patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 1),
                    patch.object(defaults, "INITIALIZATION_MARKERS", sub),
                    patch.object(gpu, "_svdTiles", new=tiles),
                    patch.object(gpu, "_randomSVD", new=randSvd),
                    patch.object(gpu, "_projectSVD", new=project),
                    patch.object(utils, "factorALS", new=als),
                    patch.object(utils, "factorSub", new=als),
                ):
                    p, q = gpu._initializeUnsupervised(
                        np,
                        np,
                        utils,
                        X,
                        k,
                        np.random.default_rng(1),
                        True,
                        np.full(m, 0.5),
                        run={"iter": 0},
                    )
                self.assertTrue(p is p0 and q is q0)

        # Cached centered workspace is released before final _eigSVD
        chunk, refs = 3, []

        def track(a):
            refs.append(weakref.ref(a))
            return a

        cp, _, _ = fakeCupy(free=8 << 30, total=16 << 30)
        cp.zeros = lambda *a, **kw: track(np.zeros(*a, **kw))
        cp.empty = lambda *a, **kw: track(np.empty(*a, **kw))
        cp.empty_like = lambda *a, **kw: track(np.empty_like(*a, **kw))
        cp.matmul = np.matmul
        src = np.ones((m, n), dtype=np.float32)
        T = dict(
            M=m,
            N=n,
            L=2,
            gl=False,
            chunk=chunk,
            B=np.empty((chunk, 2), np.uint8),
            X=src[:chunk],
            f=np.empty(chunk),
        )

        def rows(_T, _s, cache=None):
            x = src if cache is None else cache
            for b in range(0, m, chunk):
                e = min(b + chunk, m)
                yield b, e, x[b:e]

        def eig(_cp, x, rank=None):
            if rank is not None:
                self.assertEqual(len(refs), 3)
                self.assertTrue(all(r() is None for r in refs))
            cols = x.shape[1] if rank is None else rank
            s = np.ones(cols) if rank is not None else [SimpleNamespace(get=lambda: 1.0)] * cols
            return np.ones((x.shape[0], cols)), s, np.eye(x.shape[1], cols)

        for power in (0, 1):
            refs.clear()
            with (
                self.subTest(power=power),
                patch.object(gpu, "_svdRows", new=rows),
                patch.object(gpu, "_eigSVD", new=eig),
            ):
                U, S, V = gpu._randomSVD(cp, np, T, None, 2, power, np.random.default_rng(1))
            self.assertEqual((U.shape, S.shape, V.shape), ((m, 2), (2,), (n, 2)))

    def test_packed_cache_reuses_partitioned_rows_beyond_the_tile_budget(self):
        m, n, chunk = 137, 53, 17
        X, _, _, _ = makeEmFixture("packed", m, n, 4)
        B = X["data"]
        X = kernels.packedGenotypes(plink.packedFiles((B[:31], B[31:83], B[83:])), n)
        f = np.empty(m, np.float32)
        kernels.estimateFreq(X, f)
        width = (n + 3) // 4
        T = dict(
            np=np,
            G=X["data"],
            M=m,
            N=n,
            L=width,
            gl=False,
            chunk=chunk,
            B=cudaEmpty((chunk, width), dtype=np.uint8),
            f=cudaEmpty(chunk, dtype=np.float32),
            X=np.empty((chunk, n), np.float32),
            f_host=f,
            center=lambda _g, _b, a: svd.plinkChunkPacked(a[0], a[5], a[4], a[2], 0),
        )

        def factor(_cp, x, rank=None):
            u, s, v = np.linalg.svd(x, full_matrices=False)
            if rank is None:
                return u, [SimpleNamespace(get=lambda val=val: val) for val in s], v.T
            return u[:, :rank], s[:rank], v[:rank].T

        cp, _, _ = fakeCupy(
            free=0, total=8 << 30, array_empty=True, matmul=np.matmul, multiply=np.multiply
        )
        cp.asarray = np.asarray
        cp.zeros = np.zeros
        cp.empty_like = np.empty_like
        reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, (8 << 30) // 10)
        with (
            patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", 1),
            patch.object(gpu, "_eigSVD", side_effect=factor),
        ):
            for s in (None, np.arange(1, m, 2, dtype=np.uint32)):
                rows = m if s is None else len(s)
                size = rows * (width + 4)
                ref = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(71))
                for free, fail in (
                    (8 << 30, None),
                    (reserve + size, None),
                    (reserve + size - 1, None),
                    (8 << 30, (rows, width)),
                    (8 << 30, rows),
                ):

                    def allocate(shape, dtype):
                        if shape == fail:
                            raise MemoryError("Packed cache")
                        return cudaEmpty(shape, dtype=dtype)

                    with (
                        self.subTest(selected=s is not None, free=free, fail=fail),
                        patch.object(cp.cuda.runtime, "memGetInfo", return_value=(free, 8 << 30)),
                        patch.object(cp, "empty", side_effect=allocate),
                        patch.object(gpu, "_svdCopy", wraps=gpu._svdCopy) as copies,
                    ):
                        out = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(71))
                    cached = free >= reserve + size and fail is None
                    self.assertEqual(
                        copies.call_count, ((rows + chunk - 1) // chunk) * (1 if cached else 4)
                    )
                    assertSvd(out, ref)

    def test_subset_inherits_only_fit_limits_and_releases_svd_tiles(self):
        m_tot, n, k, sub = 23, 13, 6, 10
        g = (np.arange(m_tot * n).reshape(m_tot, n) % 3).astype(np.uint8)
        X = packGenotypes(g)
        f = np.full(m_tot, 0.5, dtype=np.float32)
        s = utils.initializationMarkers(m_tot, sub, np.random.default_rng(1))
        p, q = np.full((sub, k), 0.4), np.full((n, k), 1.0 / k)
        full = np.full((m_tot, k), 0.6)
        refs, calls, want, messages = [], [], {}, []

        def tiles(_cp, _np, data, freq, _k, _limit, project=False):
            a = np.empty((2, n), dtype=np.float32)
            refs.append(weakref.ref(a))
            return {"M": data["data"].shape[0], "N": n, "chunk": 2, "X": a, "f_host": freq}

        def randSvd(_cp, _np, T, selected, rank, power, _rng):
            self.assertEqual(
                (T["M"] if selected is None else len(selected), rank, power),
                (sub, k - 1, defaults.SVD_POWER_ITERATIONS),
            )
            return np.ones((sub, rank)), np.ones(rank), np.ones((n, rank))

        def factor(*_args, **_kw):
            self.assertTrue(all(r() is None for r in refs))
            release.assert_called_once_with(np, sync=False)
            return p, q

        def fit(data, P0, Q0, nrm, y, run, subset=False):
            self.assertTrue(subset and all(r() is None for r in refs))
            np.testing.assert_array_equal(data["data"], X["data"][s])
            np.testing.assert_array_equal(nrm, np.full(n, 2.0 * sub))
            self.assertTrue(y is None and P0 is p and Q0 is q)
            self.assertEqual(
                run,
                {
                    "iter": 7,
                    "tole": 3e-11,
                    "check": 1,
                    "quiet": True,
                    "gpu": False,
                    "scratch_log": messages.append,
                },
            )
            P0[:] = np.linspace(0.1, 0.9, sub * k).reshape(sub, k)
            Q0[0] = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3]
            want["Q"] = Q0.copy()
            calls.append(True)
            return {"iter": 2, "like": -100.0, "conv": True, "status": "converged", "elapsed": 0.1}

        run = {"iter": 7, "tole": 3e-11, "save": object(), "off": 20, "log": messages.append}
        with (
            patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 1),
            patch.object(defaults, "INITIALIZATION_MARKERS", sub),
            patch.object(gpu, "_svdTiles", new=tiles),
            patch.object(gpu, "_randomSVD", new=randSvd),
            patch.object(gpu, "_releaseCuda") as release,
            patch.object(utils, "factorALS", new=factor),
            patch.object(utils, "factorSub", side_effect=AssertionError("full ALS")),
            patch.object(gpu, "_projectSVD", side_effect=AssertionError("full SVD projection")),
            patch.object(gpu, "_projectP", return_value=full) as project,
            patch.object(gpu, "sqpRun", new=fit),
        ):
            P_out, Q_out = gpu._initializeUnsupervised(
                np, np, utils, X, k, np.random.default_rng(1), True, f, run
            )
        self.assertTrue(calls == [True] and P_out is full and Q_out is q)
        keep = np.ones(m_tot, dtype=bool)
        keep[s] = False
        np.testing.assert_array_equal(P_out[s], p)
        np.testing.assert_array_equal(P_out[keep], np.full((m_tot - sub, k), 0.6))
        np.testing.assert_array_equal(Q_out, want["Q"])
        self.assertEqual(project.call_count, 1)
        self.assertIn("init", run)
        self.assertEqual(len(messages), 1)
        self.assertTrue(messages[0].startswith("Subset refinement:"))

    def test_projection_matches_centered_least_squares_and_qr_fallback(self):
        for singular in (False, True):
            g, q, f, ref = makeProjectionFixture(singular=singular)
            before = q.copy()
            q.setflags(write=False)
            shapes, seen = [], []

            def empty(shape, **kw):
                shapes.append(shape)
                return cudaEmpty(shape, **kw)

            cp = SimpleNamespace(
                float32=np.float32, asarray=np.asarray, empty=empty, matmul=np.matmul
            )
            tiles = {
                "M": g.shape[0],
                "N": g.shape[1],
                "chunk": 13,
                "gl": False,
                "f_host": f,
                "B": np.empty((13, g.shape[1]), dtype=np.float32),
                "f": np.empty(13, dtype=np.float32),
            }

            def copy(T, B, _f, b, e, _s):
                self.assertIs(T, tiles)
                seen.append((b, e))
                B[:] = g[b:e].astype(np.float32) - 2.0 * f[b:e, None]

            with (
                self.subTest(singular=singular),
                patch.object(gpu, "_svdCopy", side_effect=copy),
                patch.object(gpu, "_svdCenter", side_effect=lambda _T, B, _f: B),
                patch.object(np.linalg, "qr", wraps=np.linalg.qr) as qr,
            ):
                p = gpu._projectP(cp, np, utils, tiles, q)
            self.assertEqual(qr.call_count, int(singular))
            self.assertEqual(
                (p.dtype, shapes, seen[-1]), (np.float64, [(13, q.shape[1])], (130, 139))
            )
            np.testing.assert_allclose(p, ref, atol=2e-6, rtol=0)
            np.testing.assert_array_equal(q, before)
            assertValid(p, q)

    def test_shared_marker_count_preserves_likelihood_and_missing_starts(self):
        m_tot, n, k, sub = 67, 43, 3, 20
        g = (np.arange(m_tot * n).reshape(m_tot, n) % 3).astype(np.uint8)
        called = packGenotypes(g)
        g[0, 0] = 9
        missing = packGenotypes(g)
        gl = kernels.likelihoodData(np.full((m_tot, n, 3), 1 / 3, dtype=np.float32))
        f = np.full(m_tot, 0.5, dtype=np.float32)
        p, q = np.full((m_tot, k), 0.4), np.full((n, k), 1.0 / k)
        seen = []

        def randSvd(_cp, _np, _T, s, rank, power, _rng):
            rows = m_tot if s is None else len(s)
            seen.append((mode, rows, power))
            return np.ones((rows, rank)), np.ones(rank), np.ones((n, rank))

        def cpuSvd(_X, _freq, rank, markers, _chunk, power, _rng, _s):
            seen.append((mode, markers, power))
            return np.ones((markers, rank)), np.ones(rank), np.ones((n, rank))

        with (
            patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 1),
            patch.object(defaults, "INITIALIZATION_MARKERS", sub),
            patch.object(defaults, "SVD_POWER_ITERATIONS", 7),
            patch.object(gpu, "_svdTiles", return_value={}),
            patch.object(gpu, "_randomSVD", side_effect=randSvd),
            patch.object(gpu, "_projectSVD", return_value=np.ones((m_tot, k - 1))),
            patch.object(gpu, "_projectP", return_value=p),
            patch.object(
                utils,
                "factorALS",
                side_effect=lambda U, *_a, **_kw: (p[: U.shape[0]].copy(), q.copy()),
            ),
            patch.object(utils, "factorSub", return_value=(p, q)),
            patch.object(utils, "factorSubStream", return_value=(p, q)),
            patch.object(utils, "randomSVD", side_effect=cpuSvd),
            patch.object(utils, "_projectP", return_value=p),
            patch.object(functions, "sqpRun", return_value={"iter": 1}) as cpu_fit,
            patch.object(gpu, "sqpRun", return_value={"iter": 1}) as fit,
            patch.object(gpu, "likelihoodRun", return_value={"iter": 1}) as gl_fit,
            patch.object(functions, "likelihoodRun", return_value={"iter": 1}) as cpu_gl_fit,
        ):
            for mode, X in (("CUDA called", called), ("CUDA missing", missing), ("CUDA GL", gl)):
                assertValid(
                    *gpu._initializeUnsupervised(
                        np, np, utils, X, k, np.random.default_rng(1), True, f.copy()
                    )
                )
            for mode, X in (("CPU called", called), ("CPU missing", missing), ("CPU GL", gl)):
                assertValid(
                    *utils.initializeUnsupervised({**X, "freq": f}, k, np.random.default_rng(1))
                )
            self.assertEqual(
                (fit.call_count, cpu_fit.call_count, gl_fit.call_count, cpu_gl_fit.call_count),
                (2, 2, 1, 1),
            )
            for stage in (fit, cpu_fit, gl_fit, cpu_gl_fit):
                self.assertTrue(all(c.kwargs["subset"] for c in stage.call_args_list))
        self.assertEqual(
            seen,
            [
                ("CUDA called", sub, 7),
                ("CUDA missing", sub, 7),
                ("CUDA GL", sub, 7),
                ("CPU called", sub, 7),
                ("CPU missing", sub, 7),
                ("CPU GL", sub, 7),
            ],
        )

    def test_refinement_gates_preserve_other_initializers(self):
        n, sub = 21, 20
        cases = (
            (43, "two components", False, False, 120, sub, 2, True, 1),
            (43, "three components", False, False, 120, sub, 3, True, 1),
            (43, "complete", False, False, 120, sub, 6, True, 1),
            (43, "five components", False, False, 120, sub, 5, True, 1),
            (43, "mid components", False, False, 120, sub, 16, True, 1),
            (43, "high components", False, False, 120, sub, 17, True, 1),
            (43, "missing", False, True, 120, sub, 6, True, 1),
            (43, "likelihood", True, False, 5040, sub, 6, True, 0),
            (43, "GL budget", True, False, 5039, sub, 6, True, 0),
            (43, "packed budget", False, False, 119, sub, 6, True, 1),
            (43, "all markers", False, False, 120, 43, 6, False, 0),
            (43, "small samples", False, False, 120, sub, 6, False, 0),
            (43, "one ancestry", False, False, 120, sub, 1, False, 0),
            (43, "no iterations", False, False, 120, sub, 6, False, 0),
            (2 * sub - 1, "large subset", False, False, 120, sub, 6, True, 1),
            (2 * sub, "half panel", False, False, 120, sub, 6, True, 1),
        )
        for m, name, gl, missing, budget, markers, k, refine, scans in cases:
            f = np.full(m, 0.5, dtype=np.float32)
            g = (np.arange(m * n).reshape(m, n) % 3).astype(np.uint8)
            if missing:
                g[0, 0] = 9
            X = (
                kernels.likelihoodData(np.full((m, n, 3), 1 / 3, dtype=np.float32))
                if gl
                else packGenotypes(g)
            )
            p, q = np.full((m, k), 0.4), np.full((n, k), 1.0 / k)

            def randSvd(_cp, _np, _T, s, rank, power, _rng):
                rows = m if s is None else len(s)
                self.assertEqual(rows, markers if refine else defaults.initializationMarkerCount(m))
                self.assertEqual(power, defaults.SVD_POWER_ITERATIONS)
                return np.ones((rows, rank)), np.ones(rank), np.ones((n, rank))

            with (
                self.subTest(case=name),
                patch.object(
                    defaults, "GPU_SVD_MIN_SAMPLES", n + 1 if name == "small samples" else 1
                ),
                patch.object(defaults, "INITIALIZATION_MARKERS", markers),
                patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", budget),
                patch.object(gpu, "_svdTiles", return_value={}),
                patch.object(gpu, "_randomSVD", side_effect=randSvd) as spectral,
                patch.object(gpu, "_projectSVD", return_value=np.ones((m, k - 1))),
                patch.object(gpu, "_projectP", return_value=p) as project,
                patch.object(
                    utils,
                    "factorALS",
                    side_effect=lambda U, *_a, **_kw: (p[: U.shape[0]].copy(), q.copy()),
                ),
                patch.object(utils, "factorSub", return_value=(p, q)),
                patch.object(utils, "initializeUnsupervised", return_value=(p, q)) as cpu,
                patch.object(gpu, "sqpRun", return_value={"iter": 1, "like": -10.0}) as fit,
                patch.object(
                    gpu, "likelihoodRun", return_value={"iter": 1, "like": -10.0}
                ) as gl_fit,
                patch.object(shared, "countPackedRows", wraps=shared.countPackedRows) as count,
            ):
                P_out, Q_out = gpu._initializeUnsupervised(
                    np,
                    np,
                    utils,
                    X,
                    k,
                    np.random.default_rng(1),
                    True,
                    f.copy(),
                    {"iter": 0} if name == "no iterations" else None,
                )
                self.assertEqual((gl_fit if gl else fit).call_count, int(refine))
                self.assertEqual(project.call_count, int(refine))
                self.assertEqual(
                    sum(c.args[0].shape[0] for c in count.call_args_list), markers * scans
                )
                self.assertEqual(cpu.call_count, int(name == "small samples"))
                if name == "small samples":
                    np.testing.assert_array_equal(cpu.call_args.args[0]["freq"], f)
                    self.assertEqual(cpu.call_args.kwargs["limit"], budget)
                if k == 1:
                    spectral.assert_not_called()
                    np.testing.assert_array_equal(P_out[:, 0], f.astype(float))
                    np.testing.assert_array_equal(Q_out, np.ones((n, 1)))
                if refine:
                    opts = (gl_fit if gl else fit).call_args.args[5]
                    self.assertEqual(
                        (opts["iter"], opts["tole"]), (1000, defaults.OPTIMIZER_TOLERANCE)
                    )
            self.assertEqual((P_out.shape, Q_out.shape), ((m, k), (n, k)))
            assertValid(P_out, Q_out)

    def test_prelock_gpu_planning_and_memory_safeguards(self):
        # _streamedPair must recopy Q slabs when N > n even if q_stop <= n
        cp, _, _ = fakeCupy(array_empty=True, sum=np.sum)
        p = np.full((16, 4), 0.5)
        q = np.full((12, 4), 0.25)
        p1, p2, q1, q2 = np.empty_like(p), np.empty_like(p), np.empty_like(q), np.empty_like(q)
        seen_copy_q = []
        D = {
            "cp": cp,
            "np": np,
            "mode": "streamed",
            "M": 16,
            "N": 12,
            "K": 4,
            "q_stop": 4,
            "tiled": {
                "m": 4,
                "n": 6,
                "qn": 6,
                "g": np.empty((6, 4)),
                "h": np.empty((6, 10)),
                "p32": np.empty((6, 4), np.float32),
                "q32": np.empty((6, 4), np.float32),
            },
        }
        with (
            patch.object(gpu, "_tiledQMap"),
            patch.object(gpu, "_tiledPMap"),
            patch.object(gpu, "_tiledPBlock"),
            patch.object(gpu, "_tiledSolve"),
            patch.object(gpu, "_superQ"),
            patch.object(
                gpu, "_backendTiles", side_effect=lambda _d: iter([(0, 16, 16, np.zeros((16, 3)))])
            ),
            patch.object(
                gpu, "_tiledStats", side_effect=lambda *a, **kw: seen_copy_q.append(kw["copy_q"])
            ),
        ):
            self.assertTrue(gpu._streamedPair(D, p, q, p1, p2, q1, q2, mixed=True))
        self.assertTrue(seen_copy_q and all(seen_copy_q))

        # _streamedScoreQ bypasses _tiledQMap when q_stop exceeds tiled qn
        D_score = {
            "N": 12,
            "q_stop": 10,
            "tiled": {"qn": 6},
            "likelihood": MagicMock(return_value=-42.0),
        }
        with patch.object(gpu, "_tiledQMap", side_effect=AssertionError("should not tile")):
            self.assertEqual(gpu._streamedScoreQ(D_score, p, q, mixed=True), -42.0)
        self.assertNotIn("score_q", D_score)
        D_score["likelihood"].assert_called_once_with(D_score, p, q)

        # _releaseMixed releases aliased tab before reallocation and survives OOM
        cp_oom, _, _ = fakeCupy(empty=MagicMock(side_effect=MemoryError("oom")))
        s_buf = np.zeros(16, dtype=np.float32)
        D_rel = {
            "cp": cp_oom,
            "N": 4,
            "K": 2,
            "mode": "resident",
            "blas": {
                "p": np.zeros(1),
                "s": s_buf,
                "tab": s_buf.view(np.float64),
                "g64": np.zeros((4, 2)),
            },
        }
        with patch.object(gpu, "_releaseCuda"):
            gpu._releaseMixed(D_rel)
        self.assertNotIn("tab", D_rel["blas"])
        self.assertNotIn("s", D_rel["blas"])

        # _fitStart caches informative count only on read-only likelihood arrays
        G_rw = kernels.likelihoodData(np.tile([0.5, 0.25, 0.25], (4, 3, 1)).astype(np.float32))
        G_ro = kernels.likelihoodData(G_rw["data"].copy())
        G_ro["data"].setflags(write=False)
        for G_cur, expect in ((G_rw, False), (G_ro, True)):
            D_fit = {
                "cp": cp,
                "np": np,
                "gl": True,
                "mode": "resident",
                "fold_count": object(),
                "P": p[:4],
                "Q": q[:3],
                "likelihood": lambda *a: -1.0,
            }
            with patch.object(gpu, "_foldCounts", return_value=cp.asarray(np.full(3, 8.0))):
                gpu._fitStart(D_fit, np.full(3, 8.0), {}, -1.0, G_cur)
            self.assertEqual("informative" in G_cur, expect)

        # _streamedRetry caps size to total input bytes and resets size on mixed=False fallback
        G_try = packGenotypes(np.zeros((4, 8), np.uint8))
        calls = []

        def fakeStreamed(_cp, _np, _G, _P, _Q, **kw):
            calls.append((kw["max_bytes"], kw["mixed"]))
            if kw["mixed"]:
                raise cp.cuda.memory.OutOfMemoryError("oom")
            return {"cp": cp, "P": p[:4], "Q": q[:8]}

        with (
            patch.object(defaults, "gpuTileBytes", return_value=1 << 20),
            patch.object(gpu, "_prepareOptimizer", side_effect=lambda d, *a: d),
            patch.object(gpu, "_dropInput", return_value=False),
            patch.object(gpu, "_releaseCuda"),
        ):
            gpu._streamedRetry(cp, np, fakeStreamed, G_try, p[:4], q[:8], {}, True, 0, mixed=True)
        total_bytes = G_try["data"].nbytes
        self.assertEqual(calls[0], (total_bytes, True))
        self.assertEqual(calls[-1], (total_bytes, False))

        # _makeStreamedBackend forwards chunk into _tiledRows for 4 <= K <= 16
        seen_chunk = []

        def recordRows(*a, **kw):
            seen_chunk.append(kw.get("chunk"))
            return 8

        with (
            patch.object(gpu, "_compileKernels", return_value=(defaultdict(MagicMock), 0.0)),
            patch.object(gpu, "_tiledRows", side_effect=recordRows),
            patch.object(gpu, "_tiledWorkspace", return_value={}),
            patch.object(gpu, "_finishBackend", side_effect=lambda d, *a: d),
        ):
            gpu._makeStreamedBackend(
                cp,
                np,
                packGenotypes(np.zeros((10, 4), np.uint8)),
                np.full((10, 8), 0.5),
                np.full((4, 8), 0.125),
                max_bytes=4,
                exact=True,
                mixed=True,
            )
        self.assertEqual(seen_chunk, [4])

        # CUDA source preserves non-finite QP guards and 64-bit deviance indexing
        self.assertIn("!isfinite(d)", gpu._CUDA_SOURCE)
        self.assertIn("__syncthreads_and(ok)", gpu._TILED_CUDA_SOURCE)
        self.assertIn("out[2LL * m]", gpu._CUDA_SOURCE)
        self.assertIn("out[2LL * m]", gpu._LIKELIHOOD_CUDA_SOURCE)

        # _tiledSolve caps threads by max_threads_per_block and _reuseScoreQ matches slice views
        solve_cap = MagicMock()
        solve_cap.max_threads_per_block = 384
        D_cap = {"np": np, "K": 96, "tiled": {"solve": solve_cap, "tab": 0}}
        gpu._tiledSolve(D_cap, np.empty((2, 96)), np.empty((2, 96)), True, None, None)
        self.assertEqual(solve_cap.call_args.args[1], (256,))
        D_cap["score_q"] = p[:4], q[:4], True
        self.assertTrue(gpu._reuseScoreQ(D_cap, p[:4], q[:4], True))

        # _tiledStats FP64 first=True overwrites NaN accumulators cleanly
        g_nan = np.full((2, 2), np.nan)
        h_nan = np.full((2, 3), np.nan)
        cp_mm, _, _ = fakeCupy(matmul=np.matmul)
        W_mm = {
            "s": np.zeros(4),
            "w": np.zeros(4),
            "z": np.ones((2, 3)),
            "t": np.empty(6),
            "weights": lambda _g, _b, args: (args[6].fill(1.0), args[7].fill(2.0)),
            "outer": lambda _g, _b, args: None,
        }
        D_mm = {"cp": cp_mm, "np": np, "L": 1, "tiled": W_mm}
        gpu._tiledStats(
            D_mm,
            None,
            np.ones((2, 2)),
            np.ones((2, 2)),
            0,
            0,
            g_nan,
            h_nan,
            True,
            False,
            first=True,
        )
        np.testing.assert_array_equal(g_nan, np.full((2, 2), 2.0))
        np.testing.assert_array_equal(h_nan, np.full((2, 3), 4.0))

        # _zalExtrapolate converts float64 coefficients before strict float32 .set()
        seen_a = []

        class StrictBuf:
            size = 3

            def __getitem__(self, _s):
                return self

            def set(self, arr):
                if arr.dtype != np.float32:
                    raise TypeError("float64 array cannot be set to float32 array")
                seen_a.append(arr.copy())

        cp_z, _, _ = fakeCupy(empty=lambda *_a, **_kw: StrictBuf())
        Z_s = functions.zalState(p[:2], q[:2], lib=np)
        with (
            patch.object(gpu, "_zalProducts", return_value=(np.eye(1), np.zeros(1))),
            patch.object(gpu, "_zalSolve", return_value=np.zeros(1, dtype=np.float64)),
            patch.object(gpu, "_zalCorrect"),
        ):
            self.assertTrue(
                gpu._zalExtrapolate(cp_z, p[:2], q[:2], p[:2], p[:2], q[:2], q[:2], Z_s)
            )
        self.assertEqual(len(seen_a), 1)
        self.assertEqual(seen_a[0].dtype, np.float32)

    def test_gpu_pinned_host_headroom_and_time_checkpoint(self):
        gib = 1 << 30
        mib = 1 << 20
        # Tight live host headroom skips pinned allocation before touching device caches
        cp, _, _ = fakeCupy(free=16 * gib, total=16 * gib)
        B = np.empty((256, 1024), dtype=np.uint8)
        D = dict(
            cp=cp, np=np, B=B, G_host=np.empty_like(B), M=256, N=4096, K=3, fixed=False, B_host=None
        )
        with (
            patch.object(gpu.plink, "availableHostRamBytes", return_value=400 * mib),
            patch.object(gpu, "_dropInput", side_effect=AssertionError("Unexpected drop")),
        ):
            gpu._prepareAsyncTiles(D)
        self.assertIs(D["B"], B)
        self.assertIsNone(D["B_host"])
        self.assertNotIn("async_tiles", D)

        # Sufficient live host headroom enables pinned allocation
        with patch.object(gpu.plink, "availableHostRamBytes", return_value=4 * gib):
            gpu._prepareAsyncTiles(D, cache=False)
        self.assertTrue(D.get("async_tiles", False))
        self.assertIsNotNone(D["B_host"])

        # Reusing an already-scoped pinned pair succeeds even at zero free host headroom
        with patch.object(gpu.plink, "availableHostRamBytes", return_value=0):
            self.assertTrue(gpu._hostPinnedOk(128, {"pin": (256, (None, None))}))
            self.assertFalse(gpu._hostPinnedOk(512 * mib, {"pin": (64 * mib, (None, None))}))

        # Replacing a smaller scoped pin credits its freed bytes toward live headroom
        with patch.object(gpu.plink, "availableHostRamBytes", return_value=700 * mib):
            self.assertTrue(gpu._hostPinnedOk(256 * mib, {"pin": (200 * mib, (None, None))}))

        # GPU _optimizeRun also triggers accepted-state checkpoints by elapsed time
        class _Arr:
            def __init__(self, x):
                self.x = x

            def get(self, out=None):
                if out is not None:
                    np.copyto(out, self.x)
                    return out
                return self.x.copy()

        p0 = np.full((4, 2), 0.5)
        q0 = np.full((4, 2), 0.5)
        D_opt = {
            "mode": "resident",
            "mixed": False,
            "P": _Arr(p0.copy()),
            "Q": _Arr(q0.copy()),
            "p1": _Arr(p0.copy()),
            "p2": _Arr(p0.copy()),
            "q1": _Arr(q0.copy()),
            "q2": _Arr(q0.copy()),
            "Z": {},
            "K": 2,
        }
        step = [0]

        def _prop(*_a, **_kw):
            step[0] += 1
            return -10.0 + float(step[0]), True

        saved = []
        times = iter([0.0, 5.0, 12.0, 12.0, 16.0, 26.0, 26.0, 30.0])
        run = {
            "iter": 4,
            "tole": 0.0,
            "check": 99,
            "quiet": True,
            "save": lambda _p, _q, _l, it: saved.append(it),
        }
        with (
            patch.object(defaults, "CHECKPOINT_INTERVAL", 100),
            patch.object(defaults, "CHECKPOINT_SECONDS", 10.0),
            patch.object(gpu, "_selectBackend", return_value=D_opt),
            patch.object(gpu, "_superQ"),
            patch.object(gpu, "_cudaInfo"),
            patch.object(gpu, "_fitStart", return_value=(8.0, -10.0)),
            patch.object(gpu, "_sqpProposal", side_effect=_prop),
            patch.object(gpu, "zalRestart"),
            patch.object(gpu, "perf_counter", side_effect=lambda: next(times, 30.0)),
        ):
            gpu._optimizeRun(
                np,
                np,
                {"data": np.zeros((4, 1), np.uint8)},
                p0.copy(),
                q0.copy(),
                np.full(4, 8.0),
                None,
                run,
                None,
                False,
                gl=False,
            )
        self.assertEqual(saved, [0, 2, 4])

    def test_async_pair_q32_budget_pump_unwind_and_gl_fallback_oom(self):
        # _tryAsyncPair respects host headroom and requires get_current_stream
        cp, _, _ = fakeCupy(free=16 << 30, total=16 << 30, array_empty=True)
        B = np.empty((4, 4), dtype=np.uint8)
        self.assertIsNone(gpu._tryAsyncPair(cp, np, B))
        cp.cuda.get_current_stream = lambda: SimpleNamespace(synchronize=lambda: None)
        with patch.object(gpu.plink, "availableHostRamBytes", return_value=0):
            self.assertIsNone(gpu._tryAsyncPair(cp, np, B))

        # _makeCoalescedQ32 respects optimizer+reserve VRAM and frees blocks on partial OOM
        kern = {
            "coalesced_q_fp32": object(),
            "fused_reduce32": object(),
            "solve_q_statistics": object(),
        }
        cp_tight, _, _ = fakeCupy(free=1 << 20, total=2 << 30)
        D_tight = {"cp": cp_tight, "M": 512, "N": 64, "K": 3, "fixed": False}
        self.assertIsNone(gpu._makeCoalescedQ32(D_tight, kern, 512, resident=True))

        alloc_calls = [0]

        def failThird(*a, **kw):
            alloc_calls[0] += 1
            if alloc_calls[0] == 3:
                raise MemoryError("h oom")
            return np.empty(*a, **kw)

        cp_oom, pool_oom, _ = fakeCupy(free=16 << 30, total=16 << 30, empty=failThird)
        D_oom = {"cp": cp_oom, "M": 512, "N": 64, "K": 3, "fixed": False}
        self.assertIsNone(gpu._makeCoalescedQ32(D_oom, kern, 512, resident=True))
        pool_oom.free_all_blocks.assert_called_once()

        # _asyncTilePump handles empty bounds and synchronizes both streams on abnormal unwind
        class _Stream:
            def __init__(self):
                self.syncs = 0

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def wait_event(self, _):
                pass

            def synchronize(self):
                self.syncs += 1

        class _Event:
            def record(self, _):
                pass

            def synchronize(self):
                pass

        cur_s, copy_s = _Stream(), _Stream()
        D_pump = {
            "cp": SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: cur_s)),
            "copy_stream": copy_s,
            "copy_done": [_Event(), _Event()],
            "compute_done": [_Event(), _Event()],
            "tile_copied": [False, False],
            "tile_used": [False, False],
        }
        self.assertEqual(
            list(gpu._asyncTilePump(D_pump, iter(()), lambda *_: (), lambda *_: None)), []
        )
        gen = gpu._asyncTilePump(
            D_pump, iter(((0, 2), (2, 4))), lambda *_: (), lambda b, e, *_: (b, e)
        )
        self.assertEqual(next(gen), (0, 2, (0, 2)))
        gen.close()
        self.assertEqual((copy_s.syncs, cur_s.syncs), (1, 1))

        # GL convergence-check CPU fallback catches host MemoryError cleanly
        class _Arr:
            def __init__(self, data):
                self.data = data

            def get(self, out=None):
                if out is not None:
                    np.copyto(out, self.data)
                    return out
                return self.data.copy()

            def set(self, data):
                np.copyto(self.data, data)

        p0 = np.full((4, 2), 0.5)
        q0 = np.full((4, 2), 0.5)
        cp_gl, _, _ = fakeCupy()
        D_gl = {
            "P": _Arr(p0.copy()),
            "Q": _Arr(q0.copy()),
            "p1": _Arr(p0.copy()),
            "p2": _Arr(p0.copy()),
            "q1": _Arr(q0.copy()),
            "q2": _Arr(q0.copy()),
            "Z": {},
            "K": 2,
            "mode": "resident",
            "mixed": False,
            "map": MagicMock(side_effect=MemoryError("gpu oom")),
            "likelihood": MagicMock(return_value=-10.0),
        }
        run = {"iter": 1, "tole": 1.0, "check": 99, "quiet": True}
        with (
            patch.object(defaults, "LIKELIHOOD_CONVERGENCE_WINDOW", 1),
            patch.object(gpu, "_selectBackend", return_value=D_gl),
            patch.object(gpu, "_superQ"),
            patch.object(gpu, "_cudaInfo"),
            patch.object(gpu, "_fitStart", return_value=(8.0, -10.0)),
            patch.object(gpu, "_sqpProposal", return_value=(-9.5, True)),
            patch.object(gpu, "_emMap", side_effect=MemoryError("host oom")),
            patch.object(gpu, "_releaseCuda"),
        ):
            res = gpu._optimizeRun(
                cp_gl,
                np,
                {"data": np.zeros((4, 4, 3), np.float32), "likelihoods": True},
                p0.copy(),
                q0.copy(),
                np.full(4, 8.0),
                None,
                run,
                None,
                False,
                gl=True,
            )
        self.assertEqual(res["status"], "numerical failure")
        D_gl["likelihood"].assert_not_called()

        # _tiledWorkspace handles cap=0 with MagicMock kernels for 74 < K <= 96
        cp_k80, _, _ = fakeCupy()
        kern_k80 = {
            "tile_solve": MagicMock(),
            "tile_weights": MagicMock(),
            "tile_outer": MagicMock(),
        }
        D_k80 = {"cp": cp_k80, "np": np, "M": 16, "N": 16, "K": 80, "gl": True}
        W_k80 = gpu._tiledWorkspace(D_k80, kern_k80, mixed=False, rows=16)
        self.assertEqual(W_k80.get("shared", 0), 0)

        # _projectBuffered checks get_current_stream and host headroom before pinning
        T_proj = {
            "chunk": 16,
            "M": 16,
            "N": 16,
            "B": np.empty((16, 4), dtype=np.uint8),
            "G": np.empty((16, 4), dtype=np.uint8),
            "f": np.empty(16, dtype=np.float32),
            "f_host": np.empty(16, dtype=np.float32),
        }
        cp_p, _, _ = fakeCupy()
        cp_p.cuda.alloc_pinned_memory = MagicMock(side_effect=AssertionError("Unexpected pin"))
        self.assertIsNone(gpu._projectBuffered(cp_p, np, T_proj, 4, lambda *a: None))
        cp_p.cuda.get_current_stream = lambda: SimpleNamespace()
        with patch.object(gpu.plink, "availableHostRamBytes", return_value=0):
            self.assertIsNone(gpu._projectBuffered(cp_p, np, T_proj, 4, lambda *a: None))
        cp_p.cuda.alloc_pinned_memory.assert_not_called()

    def test_resident_high_k_mixed_tiles_use_2048_within_64_mib_cap(self):
        cp = cudaMemory([64 << 30], 64 << 30)
        for k, exp_m32, exp_n32 in ((24, 2048, 2048), (32, 2048, 2048), (40, 2048, 1024)):
            D = dict(cp=cp, M=100_000, N=10_000, K=k, mode="resident", fixed=False)
            W = gpu._tiledWorkspace(D, dict.fromkeys(_TILED_NAMES), mixed=True)
            size = sum(x.nbytes for x in W.values() if hasattr(x, "nbytes"))
            with self.subTest(K=k):
                self.assertLessEqual(size, defaults.SQP_BLAS_WORKSPACE_BYTES)
                self.assertEqual((W["m"], W["n"]), (512, 512))
                self.assertEqual((W.get("m32"), W.get("n32")), (exp_m32, exp_n32))
                self.assertEqual(W["s32"].size, exp_m32 * exp_n32)
                self.assertGreaterEqual(W["g"].shape[0], max(exp_m32, exp_n32))
                self.assertEqual(W["tab"].shape, (1,))

        # Fused resident K <= 9 workspace scales tiles within 64 MiB and uses SMEM tableaux
        fused_names = gpu._FUSED_STATS + ("solve_q_statistics", "solve_p_statistics", "tile_solve")
        kern = dict.fromkeys(fused_names, object())
        for k in (2, 5, 8, 9):
            D = dict(
                cp=cp, M=100_000, N=10_000, K=k, P=cp.empty((100_000, k)), Q=cp.empty((10_000, k))
            )
            W = gpu._blasWorkspace(D, kern)
            scratch = sum(W[key].nbytes for key in ("g64", "h64", "parts", "tab"))
            with self.subTest(fused_k=k):
                self.assertLessEqual(scratch, defaults.SQP_BLAS_WORKSPACE_BYTES)
                self.assertEqual((W["m"], W["n"]), (16384, 10_000))
                self.assertEqual(W["tab"].shape, (1,))

    def test_prepare_supervision_tracks_free_spans_and_sparse_indices(self):
        # 1D labels do not require D["N"] and preserve _supervisionBytes contract
        for name, y, exp_range, has_free in (
            ("prefix", np.array([1, 2, 1, 0, 0, 0], np.uint8), (3, 6), False),
            ("suffix", np.array([0, 0, 0, 1, 2, 1], np.uint8), (0, 3), False),
            ("interlv", np.array([1, 0, 2, 1, 2, 0, 1, 2], np.uint8), (1, 6), True),
            ("full", np.array([1, 2, 3, 1], np.uint8), (0, 0), False),
        ):
            with self.subTest(layout=name):
                D = {"np": np, "cp": np, "K": 3}
                gpu._prepareSupervision(D, y)
                self.assertEqual(
                    D["y_idx"].nbytes + D["y_val"].nbytes, gpu._supervisionBytes(np, y)
                )
                self.assertEqual((D["q_start"], D["q_stop"]), exp_range)
                self.assertEqual("q_free" in D, has_free)
                if has_free:
                    np.testing.assert_array_equal(
                        D["q_free"], np.flatnonzero(y == 0).astype(np.int32)
                    )
                self.assertEqual(gpu._qCount(D), int(np.count_nonzero(y == 0)))
        # GL and bootstrap backends keep contiguous bounds without sparse q_free
        y_sp = np.array([1, 0, 2, 1, 2, 0, 1, 2], np.uint8)
        for flag in ("gl", "boot"):
            D = {"np": np, "cp": np, "K": 3, flag: True}
            gpu._prepareSupervision(D, y_sp)
            self.assertNotIn("q_free", D)
            self.assertEqual((D["q_start"], D["q_stop"]), (1, 6))
        # 2D frozen tail sets q_start=0 and q_stop=N-rows
        D2 = {"np": np, "cp": np, "N": 10, "K": 3}
        gpu._prepareSupervision(D2, np.full((4, 3), 1.0 / 3.0))
        self.assertEqual((D2["q_start"], D2["q_stop"]), (0, 6))
        self.assertEqual(gpu._qCount(D2), 6)

    def test_k9_warp_layout_high_k_resident_widening_and_chunked_solve(self):
        # K=9 uses 128-thread warp layout instead of 64-thread fallback
        self.assertEqual(gpu._kernelConfiguration(9), (128, (9 + 45) * 4 * 8, 128 * 8))
        self.assertTrue(gpu._useFused(2048, 1024, 12))
        self.assertFalse(gpu._useFused(2048, 1024, 13))

        # High-K resident mixed workspaces widen FP32 tiles within 64 MiB and chunk solves
        cp = cudaMemory([64 << 30], 64 << 30)
        for k, exp_m32 in ((64, 1024), (128, 256)):
            D = dict(cp=cp, M=100_000, N=10_000, K=k, mode="resident", fixed=False)
            W = gpu._tiledWorkspace(D, dict.fromkeys(_TILED_NAMES), mixed=True)
            size = sum(v.nbytes for v in W.values() if hasattr(v, "nbytes"))
            with self.subTest(K=k):
                self.assertLessEqual(size, defaults.SQP_BLAS_WORKSPACE_BYTES)
                self.assertEqual((W.get("m32"), W.get("n32")), (exp_m32, exp_m32))
                if k == 128:
                    self.assertEqual(W["tab"].shape, (64, 130, 130))

        # Verify _tiledSolve chunks launches cleanly when rows exceed W["tab"] capacity
        calls = []

        def fakeSolve(grid, block, args, shared_mem=0):
            calls.append((grid[0], block[0], int(args[0]), args[2].shape[0]))

        D_sol = {"np": np, "K": 128, "tiled": {"solve": fakeSolve, "tab": np.empty((64, 130, 130))}}
        x = np.zeros((150, 128))
        g = np.zeros((150, 128))
        h = np.zeros((150, 128 * 129 // 2))
        out = np.zeros((150, 128))
        gpu._tiledSolve(D_sol, x, out, True, g, h)
        self.assertEqual(calls, [(64, 256, 64, 64), (64, 256, 64, 64), (22, 256, 22, 22)])

        # Zero-row _tiledSolve is a clean no-op
        calls.clear()
        gpu._tiledSolve(D_sol, x[:0], out[:0], True, g[:0], h[:0])
        self.assertEqual(calls, [])

        # Widened n32 > r with m32 == m retains qn == n32 on resident workspaces
        D_wide = dict(cp=cp, M=512, N=16_384, K=32, mode="resident", fixed=False)
        W_wide = gpu._tiledWorkspace(D_wide, dict.fromkeys(_TILED_NAMES), mixed=True)
        self.assertEqual(W_wide["m"], 512)
        self.assertGreater(W_wide.get("n32", 0), W_wide["n"])
        self.assertEqual(W_wide["qn"], W_wide["n32"])

        # _releaseMixed drops m32/fused_groups and unused g64/h64 when solve is None
        D_rel = {
            "cp": cp,
            "N": 16,
            "K": 8,
            "mode": "resident",
            "blas": {
                "p": np.zeros(1),
                "s": np.zeros(1),
                "g64": np.zeros((4, 8)),
                "h64": np.zeros((4, 36)),
                "tab": np.zeros(1),
                "fused_groups": 2,
                "solve": None,
            },
            "tiled": {
                "p32": np.zeros(1),
                "m32": 1024,
                "n32": 1024,
                "fused": object(),
                "fused_groups": 2,
                "parts": np.zeros(1),
            },
        }
        with patch.object(gpu, "_releaseCuda"):
            gpu._releaseMixed(D_rel)
        for key in ("g64", "h64", "tab", "fused_groups"):
            self.assertNotIn(key, D_rel["blas"])
        for key in ("m32", "n32", "fused", "fused_groups", "parts"):
            self.assertNotIn(key, D_rel["tiled"])


if __name__ == "__main__":
    unittest.main()
