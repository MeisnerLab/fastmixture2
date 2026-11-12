"""Check exact device EM maps, rescue selection and bounded storage."""

__author__ = "Jonas Meisner"

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from helpers import assertValid, loadCupy, packGenotypes

from fastmixture2 import functions, gpu, kernels


### Check lazy setup and the shared CPU escape without CUDA
class EmPlanTest(unittest.TestCase):
    def test_setup_shares_kernels_and_omits_unused_projection_state(self):
        cp = SimpleNamespace(
            cuda=SimpleNamespace(Stream=lambda **kw: object(), Event=lambda **kw: object())
        )
        for K in (5, 17, 128):
            for gl in (False, True):
                for mode in ("resident", "streamed"):
                    for fixed in (False, True):
                        D = {
                            "cp": cp,
                            "K": K,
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
                            self.subTest(K=K, gl=gl, mode=mode, fixed=fixed),
                            patch.object(gpu, "_compileKernels") as compile,
                        ):
                            E = gpu._emBackend(D, fixed, kern)
                            compile.assert_not_called()
                            if K > 16:
                                self.assertIs(E["map_q"], gpu._blasEmQMap)
                                self.assertEqual(set(E), {"map_q"} if fixed else {"map", "map_q"})
                                if not fixed:
                                    self.assertIs(E["map"], gpu._blasEmMap)
                                continue
                            self.assertEqual(E["q_mem"], K * 128 * 8)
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

    def test_rescue_symbols_reuse_the_tiled_module(self):
        mods = []

        def module(**kwargs):
            mod = SimpleNamespace(get_function=lambda name: (len(mods), name))
            mods.append(mod)
            return mod

        cp = SimpleNamespace(
            RawModule=module, cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0))
        )
        with patch.dict(gpu._CUDA_MODULES, clear=True):
            gpu._compileKernels(cp, 10, 64, ("tile_solve",))
            gpu._compileKernels(cp, 10, 64, ("update_q_packed_em",))
            self.assertEqual(len(mods), 1)
            gpu._compileKernels(cp, 10, 64, ("update_q_likelihood",), gl=True, opt=True)
            self.assertEqual(len(mods), 2)

    def test_exact_em_workspace_is_bounded_at_sample_shards(self):
        for M, N, K in ((139, 137, 17), (1_000_000, 400_000, 32), (1_000_000, 400_000, 128)):
            with (
                self.subTest(M=M, N=N, K=K),
                patch.object(gpu, "_compileKernels", return_value=({}, 0.0)),
            ):
                W = gpu._emWorkspace({"cp": np, "M": M, "N": N, "K": K, "block": 128})
            size = sum(x.nbytes for x in W.values() if isinstance(x, np.ndarray))
            self.assertLessEqual(size, gpu.defaults.SQP_BLAS_WORKSPACE_BYTES)
            self.assertLessEqual(W["n"], min(N, 4096))
            self.assertLessEqual(W["m"], min(M, 2048))

    def test_device_rescue_reuses_its_setup(self):
        cp = SimpleNamespace(
            cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=MemoryError))
        )
        args = tuple(object() for _ in range(10))
        for mode, gl in ((mode, gl) for mode in ("resident", "streamed") for gl in (False, True)):
            D, E = {"cp": cp, "mode": mode, "gl": gl}, {}
            with (
                self.subTest(mode=mode, gl=gl),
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

    def test_allocation_failure_reuses_the_cpu_rescue(self):
        cp = SimpleNamespace(
            cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=MemoryError))
        )
        args = tuple(object() for _ in range(10))
        for mode in ("resident", "streamed"):
            for gl, setup_fails in ((False, False), (False, True), (True, False)):
                D = {"cp": cp, "mode": mode, "gl": gl, "em_blas": object()}
                with (
                    self.subTest(mode=mode, gl=gl, setup_fails=setup_fails),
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

    def test_streamed_statistics_use_the_output_buffer(self):
        q = np.full((3, 5), 0.2)
        out = np.empty_like(q)
        seen = []

        def accumulate(grid, block, args, shared_mem):
            self.assertIs(args[-1], out)
            out[:] += 1
            seen.append("tile")

        def solve(grid, block, args):
            self.assertIs(args[-1], out)
            self.assertIs(args[-2], out)
            self.assertIs(args[-3], q)
            self.assertEqual(seen, ["tile", "tile"])
            np.testing.assert_array_equal(out, 2)
            out[:] = q

        D = {
            "np": np,
            "N": 3,
            "block": 32,
            "dims": (3, 1),
            "em": {"q_mem": 64, "q_em": accumulate, "q_em_solve": solve},
        }
        tiles = ((0, 1, 1, object()), (1, 2, 1, object()))
        with patch.object(gpu, "_backendTiles", return_value=iter(tiles)):
            gpu._streamedEmQMap(D, np.full((2, 5), 0.5), q, out)
        np.testing.assert_array_equal(out, q)


### Compare actual CUDA EM maps and safeguarded candidates with CPU maps
class CudaEmTest(unittest.TestCase):
    def setUpClass(cls):
        cls.cp = loadCupy()

    setUpClass = classmethod(setUpClass)

    def test_exact_em_covers_marker_and_sample_tile_tails(self):
        cp = self.cp
        M, N, K = 263, 4101, 17
        rng = np.random.default_rng(27431)
        P = rng.uniform(0.1, 0.9, (M, K))
        P[0], P[1] = 1e-5, 1 - 1e-5
        Q = rng.dirichlet(np.ones(K), N)
        x = rng.integers(0, 3, (M, N), dtype=np.uint8)
        x[3], x[:, -1] = 9, 9
        x[::13, ::11] = 9
        L = rng.uniform(0.01, 1.0, (M, N, 3)).astype(np.float32)
        L /= L.sum(axis=2, keepdims=True)
        L[3], L[:, -1] = np.float32(1 / 3), np.float32(1 / 3)
        a, b = np.empty_like(P), np.empty_like(P)
        c, d = np.empty_like(Q), np.empty_like(Q)
        for gl in (False, True):
            G = kernels.likelihoodData(L) if gl else packGenotypes(x)
            G = kernels.foldView(G, 2, 5, 27431)
            functions._emMaps(G, P, Q, np.zeros_like(Q), a, b, c, d, None)
            for mode in ("resident", "streamed"):
                if mode == "resident":
                    make = gpu._likelihoodResidentBackend if gl else gpu._residentBackend
                    D = make(cp, np, G, P, Q)
                else:
                    make = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                    D = make(
                        cp,
                        np,
                        G,
                        P,
                        Q,
                        max_bytes=31 * G["data"][0].nbytes,
                        exact=True,
                        prefetch=False,
                    )
                gpu._prepareOptimizer(D, None, False)
                E = D["em"] = gpu._emBackend(D, False)
                with self.subTest(mode=mode, gl=gl):
                    E["map"](D, D["P"], D["Q"], D["p1"], D["q1"])
                    np.testing.assert_allclose(D["p1"].get(), a, atol=2e-12, rtol=1e-12)
                    np.testing.assert_allclose(D["q1"].get(), c, atol=2e-12, rtol=1e-12)
                    E["map_q"](D, D["P"], D["Q"], D["q1"])
                    np.testing.assert_allclose(D["q1"].get(), c, atol=2e-12, rtol=1e-12)
                    size = sum(v.nbytes for v in E["em_blas"].values() if isinstance(v, cp.ndarray))
                    self.assertLessEqual(size, gpu.defaults.SQP_BLAS_WORKSPACE_BYTES)

    def test_maps_preserve_precision_modes_masks_and_missing_rows(self):
        cp = self.cp
        for K in (1, 5, 17, 128):
            rng = np.random.default_rng(21743 + K)
            M, N = 139, 137
            P = rng.uniform(0.1, 0.9, (M, K))
            P[0], P[1] = 1e-5, 1 - 1e-5
            Q = rng.dirichlet(np.ones(K), N)
            x = rng.integers(0, 3, (M, N), dtype=np.uint8)
            x[0], x[1], x[3], x[:, 7] = 0, 2, 9, 9
            x[::13, ::11] = 9
            G = packGenotypes(x)
            if K == 5:
                G = kernels.foldView(G, 2, 5, 21743)
            before = G["data"].tobytes()
            for storage in ("resident", "streamed"):
                for mode in ("joint", "fixed", "supervised"):
                    fixed = mode == "fixed"
                    y = np.zeros(N, dtype=np.uint8) if mode == "supervised" else None
                    if y is not None:
                        y[:2] = [1, min(K, 2)]
                    q = Q.copy()
                    if y is not None:
                        kernels.superQ(q, y)
                    a, b = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
                    c, d = np.empty_like(q), np.empty_like(q)
                    functions._emMaps(G, P, q, np.zeros_like(q), a, b, c, d, y)
                    if storage == "resident":
                        D = gpu._residentBackend(cp, np, G, P, q, fixed=fixed)
                    else:
                        D = gpu._streamedBackend(
                            cp,
                            np,
                            G,
                            P,
                            q,
                            fixed=fixed,
                            max_bytes=31 * G["data"][0].nbytes,
                            exact=True,
                            prefetch=False,
                        )
                    gpu._prepareOptimizer(D, y, fixed)
                    E = D["em"] = gpu._emBackend(D, fixed)
                    p1, p2, q1, q2 = (D[k] for k in ("p1", "p2", "q1", "q2"))
                    with self.subTest(K=K, storage=storage, mode=mode):
                        if fixed:
                            E["map_q"](D, D["P"], D["Q"], q1)
                            E["map_q"](D, D["P"], q1, q2)
                        else:
                            E["map"](D, D["P"], D["Q"], p1, q1)
                            gpu._superQ(D, q1)
                            E["map"](D, p1, q1, p2, q2)
                        gpu._superQ(D, q2)
                        np.testing.assert_allclose(q1.get(), c, atol=2e-12, rtol=1e-12)
                        np.testing.assert_allclose(q2.get(), d, atol=2e-12, rtol=1e-12)
                        if not fixed:
                            np.testing.assert_allclose(p1.get(), a, atol=2e-12, rtol=1e-12)
                            np.testing.assert_allclose(p2.get(), b, atol=2e-12, rtol=1e-12)
                        np.testing.assert_array_equal(D["P"].get(), P)
                        np.testing.assert_array_equal(D["Q"].get(), q)
                        np.testing.assert_array_equal(q2.get()[7], q[7])
                        np.testing.assert_array_equal((D["P"] if fixed else p2).get()[3], P[3])
                        assertValid((D["P"] if fixed else p2).get(), q2.get())
                        self.assertEqual(G["data"].tobytes(), before)
                    del D, E, p1, p2, q1, q2
                    gpu._releaseCuda(cp)

    def test_weak_qn_uses_the_better_second_em_map(self):
        cp = self.cp
        rng = np.random.default_rng(21747)
        M, N, K = 71, 53, 5
        G = packGenotypes(rng.integers(0, 3, (M, N), dtype=np.uint8))
        P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
        for storage in ("resident", "streamed"):
            for fixed in (False, True):
                if storage == "resident":
                    D = gpu._residentBackend(cp, np, G, P, Q, fixed=fixed)
                else:
                    D = gpu._streamedBackend(
                        cp,
                        np,
                        G,
                        P,
                        Q,
                        fixed=fixed,
                        max_bytes=19 * G["data"][0].nbytes,
                        exact=True,
                        prefetch=False,
                    )
                gpu._prepareOptimizer(D, None, fixed)
                p1, p2, q1, q2 = (D[k] for k in ("p1", "p2", "q1", "q2"))
                a, b = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
                c, d = np.empty_like(Q), np.empty_like(Q)
                functions._emMaps(G, P, Q, np.zeros_like(Q), a, b, c, d)
                initial = D["likelihood"](D, D["P"], D["Q"])
                ref = kernels.loglikeMissing(G, P if fixed else b, d)

                def weak(cp, q, q1, q2, out, p=None, p1=None, p2=None, po=None):
                    cp.copyto(out, q + 1e-9 * (q2 - q))
                    if po is not None:
                        cp.copyto(po, p + 1e-9 * (p2 - p))

                with (
                    self.subTest(storage=storage, fixed=fixed),
                    patch.object(gpu, "_qn", side_effect=weak),
                    patch.object(cp, "asnumpy", side_effect=AssertionError("EM left the device")),
                ):
                    val, first = gpu._emProposal(
                        D, G, P, D["P"], D["Q"], p1, p2, q1, q2, initial, None, fixed, 1e-3
                    )
                    tiny = D["likelihood"](D, D["P"] if fixed else p1, q1)
                    self.assertTrue(kernels.scoreImproves(tiny, initial))
                    self.assertLess(tiny - initial, 1e-3)
                    self.assertFalse(first)
                    self.assertGreater(ref - initial, 1e-3)
                    self.assertAlmostEqual(val, ref, places=9)
                    np.testing.assert_allclose(q2.get(), d, atol=2e-12, rtol=1e-12)
                    if not fixed:
                        np.testing.assert_allclose(p2.get(), b, atol=2e-12, rtol=1e-12)
                del D, p1, p2, q1, q2
                gpu._releaseCuda(cp)
