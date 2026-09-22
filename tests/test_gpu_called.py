"""Regression tests for called-genotype GPU planning."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import cudaAux, makeFixture, packGenotypes

from fastmixture2 import defaults, functions, gpu, kernels, shared, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.kernels import isFoldMasked, packedGenotypes
from fastmixture2.main import buildParser

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check GPU planning with CPU test doubles
class GpuCalledTest(unittest.TestCase):
    def test_nonfinite_em_confirmation_preserves_accepted_device_state(self):
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                p, q = P.copy(), Q.copy()
                D = {
                    "cp": np, "np": np, "P": p, "Q": q,
                    "M": M, "N": N, "K": K, "mode": "streamed",
                }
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
                    patch.object(gpu, "_cpuEmProposal", return_value=(np.nan, True)),
                    patch.object(gpu, "_finishCuda") as finish,
                ):
                    gpu._sqpRun(
                        np, np, packGenotypes(G), P, Q, np.full(N, 2.0 * M), None,
                        {"iter": 2, "off": 1, "tole": 1.0, "check": 10, "quiet": True},
                        -100.0, None, fixed,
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
        cp = SimpleNamespace(asarray=np.asarray, empty=np.empty, float64=np.float64, cuda=cuda)
        requested = []

        ### Record one requested called-genotype kernel set
        def compileKernels(_cp, _K, _block, names, **_kwargs):
            requested.extend(names)
            return {name: MagicMock() for name in names}, 0.0

        with (
            patch.object(gpu, "_compileKernels", side_effect=compileKernels),
            patch.object(gpu, "_prepareAux", return_value=0.0),
        ):
            D = gpu._residentBackend(cp, np, packGenotypes(G), P, Q, mixed=True, fixed=True)
        self.assertIn("update_q_packed", requested)
        self.assertIn("update_q_packed_fp32", requested)
        self.assertNotIn("update_p_packed", requested)
        self.assertNotIn("update_p_packed_fp32", requested)
        self.assertTrue(D["map"] is None and D["p_map"] is None and (D["p_map32"] is None))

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

    @patch.object(gpu, "_auxKernels", new=cudaAux)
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
            "stats_mem": 256,
            "q_map": qMap,
            "q_map32": None,
            "p_map": pMap,
            "p_map32": None,
            "G": np.empty((1, 1), dtype=np.uint8),
            "dims": (p.shape[0], q.shape[0], 1),
            "V": np.eye(K),
        }
        gpu._prepareSupervision(D, y)
        gpu._residentMap(D, p, q, p_out, q_out)
        expected = np.random.default_rng(12).random(q.shape)
        kernels.initQ(expected, y)
        np.testing.assert_array_equal(seen[0][y > 0], expected[y > 0])
        np.testing.assert_array_equal(q_out[y > 0], expected[y > 0])

    @patch.object(gpu, "_auxKernels", new=cudaAux)
    def test_gpu_called_batch_qn_uses_packed_window_kernels(self):
        p = P[:10].copy()
        q = Q[:8].copy()
        p0 = p.copy()
        p1, p2 = np.empty_like(p), np.empty_like(p)
        q1, q2 = np.empty_like(q), np.empty_like(q)
        q_dims, p_dims, seen = [], [], []

        ### Emulate one packed Q statistic kernel
        def qMap(_grid, _block, args, shared_mem):
            q_dims.append(tuple(int(x) for x in args[1:4]))
            args[-1][:] = args[-3]
            self.assertGreaterEqual(shared_mem, 1)

        ### Emulate one packed P statistic kernel
        def pMap(_grid, _block, args, shared_mem):
            p_dims.append(tuple(int(x) for x in args[1:4]))
            seen.append(args[-2].copy())
            args[-1][:] = np.clip(args[-3] + 0.01, 1e-5, 1.0 - 1e-5)
            self.assertGreaterEqual(shared_mem, 1)

        ### Accept the second controlled map
        def jump(_cp, p_out, _p, _p1, p_second, q_out, _q, _q1, q_second):
            p_out[:] = p_second
            q_out[:] = q_second

        D = {
            "np": np,
            "cp": np,
            "K": K,
            "N": q.shape[0],
            "L": 2,
            "block": 32,
            "stats_mem": 256,
            "q_map": qMap,
            "q_map32": None,
            "p_map": pMap,
            "p_map32": None,
            "G": np.empty((p.shape[0], 2), dtype=np.uint8),
            "V": np.eye(K),
        }
        y = np.zeros(q.shape[0], dtype=np.uint8)
        y[::3] = np.resize(np.arange(1, K + 1, dtype=np.uint8), y[::3].shape)
        gpu._prepareSupervision(D, y)
        with patch.object(gpu, "_qnPair", side_effect=jump):
            gpu._residentBatchMap(D, 2, 7, p, q, p1, p2, q1, q2)
        self.assertEqual(q_dims, [(5, q.shape[0], 2)] * 2)
        self.assertEqual(p_dims, [(5, q.shape[0], 2)] * 2)
        np.testing.assert_array_equal(p[:2], p0[:2])
        np.testing.assert_array_equal(p[7:], p0[7:])
        self.assertTrue(np.all(p[2:7] > p0[2:7]))
        expected = np.random.default_rng(12).random(q.shape)
        kernels.initQ(expected, y)
        np.testing.assert_array_equal(seen[0][y > 0], expected[y > 0])
        np.testing.assert_array_equal(q[y > 0], expected[y > 0])

    def test_gpu_called_warm_phase_restores_checkpoint(self):
        p0, q0 = P[:8].copy(), Q[:6].copy()
        p, q = MagicMock(), MagicMock()
        batch = MagicMock()
        D = {"M": 8, "mode": "resident", "batch_map": batch, "likelihood": lambda *_args: 9.0}
        L = gpu._miniBatchWarm(
            np,
            D,
            p,
            q,
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            p0,
            q0,
            np.random.default_rng(37),
            10.0,
            {
                "batches": 4,
                "hybrid_min_block_markers": 1,
                "hybrid_warm_iterations": 2,
                "quiet": True,
            },
        )
        self.assertEqual(L, 10.0)
        self.assertEqual(batch.call_count, 8)
        p.set.assert_called_once_with(p0)
        q.set.assert_called_once_with(q0)

    @patch.object(gpu, "_auxKernels", new=cudaAux)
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
        with patch.object(gpu, "_backendTiles", return_value=iter(tiles)):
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
            rows = list(gpu._backendTiles(D, cache=True))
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
            list(gpu._backendTiles(D, cache=True))
        self.assertTrue(D["cache_ready"])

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
            rows = list(gpu._backendTiles(D, cache=True))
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

    def test_hybrid_gpu_dispatches_directly_without_cpu_warm_phase(self):
        geno = packGenotypes(G)
        p = P.copy()
        q = Q.copy()
        q_nrm = np.full(N, 2.0 * M)
        expected = {"like": -123.0, "iter": 2, "conv": True}
        run = {"iter": 2, "tole": 1e-9, "check": 5, "batches": 32, "gpu": True}
        with (
            patch.object(defaults, "FULL_MAP_CROSSOVER", 0),
            patch.object(
                functions, "batQuasi", side_effect=AssertionError("GPU path entered CPU warm phase")
            ) as warm,
            patch.object(gpu, "sqpRun", return_value=expected) as mocked,
        ):
            res = functions.hybridRun(geno, p, q, q_nrm, None, np.random.default_rng(4), run)
        self.assertIs(res, expected)
        warm.assert_not_called()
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
            res = functions.hybridRun(
                geno, P.copy(), Q.copy(), q_nrm, y, np.random.default_rng(3), run
            )
            self.assertIs(res, expected)
            self.assertIs(mocked.call_args.args[4], y)
            self.assertIs(mocked.call_args.kwargs["fixed"], False)

            res = functions.hybridRun(
                geno, P.copy(), Q.copy(), q_nrm, None, np.random.default_rng(3), run, fixed=True
            )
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
        def initialize(X, k, _rng, strict=True):
            self.assertTrue(isFoldMasked(X))
            self.assertEqual(k, K)
            self.assertIs(strict, False)
            starts.append(X["fold"])
            return P.copy(), Q.copy()

        ### Inspect one independently initialized masked CUDA fold
        def fit(X, P0, Q0, q_nrm, y, run, L0=None, rng=None, fixed=False):
            self.assertTrue(isFoldMasked(X))
            self.assertIs(y, None)
            self.assertIs(L0, None)
            self.assertIs(fixed, False)
            self.assertIsNot(rng, None)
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
                app._validateArgs(args, True)


if __name__ == "__main__":
    unittest.main()
