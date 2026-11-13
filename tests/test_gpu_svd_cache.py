"""Check bounded centered and packed reuse in CUDA initialization."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from helpers import assertSvd, cudaEmpty, loadCupy, makeEmFixture, packGenotypes, writeBeagle

from fastmixture2 import defaults, gpu, kernels, plink, svd, utils


### Check packed cache sizing and source reads without CUDA
class SvdPlanTest(unittest.TestCase):
    def test_packed_cache_reuses_partitioned_rows_beyond_the_tile_budget(self):
        M, N, chunk = 137, 53, 17
        G, _, _, _ = makeEmFixture("packed", M, N, 4)
        X = G["data"]
        G = kernels.packedGenotypes(plink.packedFiles((X[:31], X[31:83], X[83:])), N)
        f = np.empty(M, np.float32)
        kernels.estimateFreq(G, f)
        width = (N + 3) // 4
        T = dict(
            np=np,
            G=G["data"],
            M=M,
            N=N,
            L=width,
            gl=False,
            chunk=chunk,
            B=cudaEmpty((chunk, width), dtype=np.uint8),
            f=cudaEmpty(chunk, dtype=np.float32),
            X=np.empty((chunk, N), np.float32),
            f_host=f,
        )

        def center(_grid, _block, args):
            b, _, n, _, freq, x = args
            svd.plinkChunkPacked(b, x, freq, n, 0)

        def factor(_cp, x, k=None):
            u, s, v = np.linalg.svd(x, full_matrices=False)
            if k is None:
                return u, [SimpleNamespace(get=lambda x=x: x) for x in s], v.T
            return u[:, :k], s[:k], v[:k].T

        cp = SimpleNamespace(
            float32=np.float32,
            uint8=np.uint8,
            asarray=np.asarray,
            asnumpy=np.asarray,
            zeros=np.zeros,
            empty=cudaEmpty,
            empty_like=np.empty_like,
            matmul=np.matmul,
            multiply=np.multiply,
            cuda=SimpleNamespace(
                runtime=SimpleNamespace(memGetInfo=lambda: (0, 8 << 30)),
                memory=SimpleNamespace(OutOfMemoryError=MemoryError),
            ),
        )
        T["center"] = center
        reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, (8 << 30) // 10)
        with (
            patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", 1),
            patch.object(gpu, "_eigSVD", side_effect=factor),
        ):
            for s in (None, np.arange(1, M, 2, dtype=np.uint32)):
                m = M if s is None else len(s)
                size = m * (width + 4)
                ref = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(71))
                for free, fail in (
                    (8 << 30, None),
                    (reserve + size, None),
                    (reserve + size - 1, None),
                    (8 << 30, (m, width)),
                    (8 << 30, m),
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
                        copies.call_count, ((m + chunk - 1) // chunk) * (1 if cached else 4)
                    )
                    assertSvd(out, ref)


### Check the actual cached and streamed CUDA SVD paths
class SvdCacheTest(unittest.TestCase):
    def test_centering_and_frequency_kernels_are_shared_across_k(self):
        cp = loadCupy()
        try:
            for kind in ("packed", "likelihood"):
                G, _, _, _ = makeEmFixture(kind, 137, 53, 3)
                f = np.empty(137, np.float32)
                kernels.estimateFreq(G, f)
                ref = np.empty((137, 53), np.float32)
                utils._centeredChunk(G, ref, f, 0)
                previous = None
                for k in (3, 10, 32, 128):
                    T = gpu._svdTiles(cp, np, G, f, k, 6 << 10)
                    if previous is not None:
                        self.assertIs(T["center"], previous["center"])
                        self.assertIs(T["estimate"], previous["estimate"])
                    out = np.empty_like(ref)
                    for b, e, X in gpu._svdRows(T):
                        X.get(out=out[b:e])
                    np.testing.assert_allclose(out, ref, atol=3e-7, rtol=3e-7)
                    if kind == "likelihood":
                        np.testing.assert_allclose(gpu._svdFrequencies(T), f, atol=3e-6, rtol=0)
                    previous = T
        finally:
            gpu._releaseCuda(cp)

    def test_single_population_cached_frequencies_skip_svd_storage(self):
        cp = loadCupy()
        try:
            rng = np.random.default_rng(955)
            L = rng.dirichlet([0.4, 0.4, 0.4], (31, 257)).astype(np.float32)
            G = kernels.likelihoodData(L)
            f = np.linspace(0.2, 0.8, 31, dtype=np.float32)
            for readonly in (False, True):
                f.setflags(write=not readonly)
                X = {**G, "freq": f}
                with (
                    self.subTest(readonly=readonly),
                    patch.object(gpu, "_svdTiles", side_effect=AssertionError("SVD allocated")),
                ):
                    p, q = gpu.initializeUnsupervised(X, 1, np.random.default_rng(956))
                np.testing.assert_array_equal(p[:, 0], f.astype(float))
                np.testing.assert_array_equal(q, np.ones((257, 1)))
        finally:
            gpu._releaseCuda(cp)

    def test_likelihood_initialization_saves_and_reuses_device_frequencies(self):
        loadCupy()
        rng = np.random.default_rng(956)
        L = rng.dirichlet([0.4, 0.4, 0.4], (31, 257))
        scan, observed = gpu._svdFrequencies, []

        def frequencies(T):
            f = scan(T)
            observed.append(f.copy())
            return f

        with tempfile.TemporaryDirectory() as dr:
            source, cache = Path(dr) / "panel.beagle.gz", Path(dr) / "panel.gl.npy"
            writeBeagle(source, L)
            G, _, _, _, _ = utils.readBeagle(source, cache)
            key = utils._likelihoodCacheKey(cache)
            with patch.object(gpu, "_svdFrequencies", side_effect=frequencies):
                p0, q0 = gpu.initializeUnsupervised(G, 3, np.random.default_rng(957))
            self.assertEqual(len(observed), 1)
            self.assertEqual(utils._likelihoodCacheKey(cache), key)
            loaded, _, _, _, reused = utils.readBeagle(source, cache)
            self.assertTrue(reused and "freq" in loaded)
            np.testing.assert_array_equal(loaded["freq"], observed[0])
            with patch.object(gpu, "_svdFrequencies", side_effect=AssertionError("GL rescanned")):
                p1, q1 = gpu.initializeUnsupervised(loaded, 3, np.random.default_rng(957))
            np.testing.assert_allclose(p1, p0, atol=2e-6, rtol=2e-6)
            np.testing.assert_allclose(q1, q0, atol=2e-6, rtol=2e-6)

    def test_cached_svd_matches_streamed_tiles(self):
        cp = loadCupy()
        rng = np.random.default_rng(957)
        G = packGenotypes(rng.integers(0, 3, (137, 53), dtype=np.uint8))
        L = rng.uniform(0.01, 1.0, (137, 53, 3)).astype(np.float32)
        L /= L.sum(axis=2, keepdims=True)
        for G in (G, kernels.likelihoodData(L, check=False)):
            f = np.empty(137, dtype=np.float32)
            kernels.estimateFreq(G, f)
            T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
            for s in (None, np.arange(1, 137, 2, dtype=np.uint32)):
                with patch.object(cp.cuda.runtime, "memGetInfo", return_value=(0, 8 << 30)):
                    ref = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(958))
                out = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(958))
                assertSvd(out, ref)

    def test_cache_obeys_workspace_and_device_reserve(self):
        cp = loadCupy()
        rng = np.random.default_rng(959)
        G = packGenotypes(rng.integers(0, 3, (137, 53), dtype=np.uint8))
        f = np.empty(137, dtype=np.float32)
        kernels.estimateFreq(G, f)
        T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
        size = 4 * 137 * 53
        work = sum(T[x].nbytes for x in ("B", "X", "f"))
        packed = 137 * (G["data"].shape[1] + 4)
        cap = size + work
        reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, (8 << 30) // 10)
        cases = (
            (cap, 8 << 30, "centered"),
            (cap - 1, 8 << 30, "packed"),
            (packed + work, 8 << 30, "packed"),
            (packed + work - 1, 8 << 30, "packed"),
            (0, 8 << 30, "packed"),
            (cap, reserve + packed, "packed"),
            (cap, reserve + packed - 1, "streamed"),
            (cap, 0, "streamed"),
        )
        for budget, free, expected in cases:
            with (
                self.subTest(budget=budget, free=free),
                patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", budget),
                patch.object(cp.cuda.runtime, "memGetInfo", return_value=(free, 8 << 30)),
                patch.object(gpu, "_svdRows", wraps=gpu._svdRows) as rows,
            ):
                gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(960))
            states = [call.args[2] if len(call.args) > 2 else None for call in rows.call_args_list]
            raw = sum(x is None for x in states)
            cached = [x for x in states if x is not None]
            self.assertEqual(raw, {"centered": 1, "packed": 0, "streamed": 3}[expected])
            self.assertEqual(len(cached), 0 if expected == "streamed" else 3)
            self.assertTrue(all(isinstance(x, tuple) == (expected == "packed") for x in cached))
            for x in cached:
                size = sum(v.nbytes for v in x) if isinstance(x, tuple) else x.nbytes
                if not isinstance(x, tuple):
                    self.assertLessEqual(size + work, budget)
                self.assertLessEqual(size + reserve, free)

    def test_centered_cache_failure_preserves_svd(self):
        cp = loadCupy()
        rng = np.random.default_rng(961)
        G = packGenotypes(rng.integers(0, 3, (137, 53), dtype=np.uint8))
        f = np.empty(137, dtype=np.float32)
        kernels.estimateFreq(G, f)
        T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
        with patch.object(cp.cuda.runtime, "memGetInfo", return_value=(0, 8 << 30)):
            ref = gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(962))
        empty = cp.empty
        failed = []

        def allocate(shape, *args, **kwargs):
            if shape == (137, 53):
                failed.append(shape)
                raise cp.cuda.memory.OutOfMemoryError(4 * 137 * 53, 0)
            return empty(shape, *args, **kwargs)

        with patch.object(cp, "empty", side_effect=allocate):
            out = gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(962))
        self.assertEqual(len(failed), 1)
        assertSvd(out, ref)

    def test_packed_cache_matches_streamed_missing_and_tail_tiles(self):
        cp = loadCupy()
        try:
            rng = np.random.default_rng(963)
            g = rng.integers(0, 3, (137, 53), dtype=np.uint8)
            g[::7, ::5] = 9
            G = packGenotypes(g)
            f = np.empty(137, dtype=np.float32)
            kernels.estimateFreq(G, f)
            T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
            work = sum(T[x].nbytes for x in ("B", "X", "f"))
            for s in (None, np.arange(1, 137, 2, dtype=np.uint32)):
                M = 137 if s is None else s.size
                budget = work + M * (G["data"].shape[1] + 4)
                with patch.object(cp.cuda.runtime, "memGetInfo", return_value=(0, 8 << 30)):
                    ref = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(964))
                with (
                    patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", budget),
                    patch.object(gpu, "_svdRows", wraps=gpu._svdRows) as rows,
                ):
                    out = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(964))
                self.assertTrue(
                    all(isinstance(call.args[2], tuple) for call in rows.call_args_list)
                )
                assertSvd(out, ref)
        finally:
            gpu._releaseCuda(cp)

    def test_packed_cache_allocation_failures_preserve_streamed_svd(self):
        cp = loadCupy()
        try:
            rng = np.random.default_rng(965)
            G = packGenotypes(rng.integers(0, 3, (137, 53), dtype=np.uint8))
            f = np.empty(137, dtype=np.float32)
            kernels.estimateFreq(G, f)
            T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
            work = sum(T[x].nbytes for x in ("B", "X", "f"))
            cap = work + 137 * (G["data"].shape[1] + 4)
            with patch.object(cp.cuda.runtime, "memGetInfo", return_value=(0, 8 << 30)):
                ref = gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(966))
            empty = cp.empty
            for target in ((137, G["data"].shape[1]), 137):
                failed = []

                def allocate(shape, *args, **kwargs):
                    if shape == target:
                        failed.append(shape)
                        raise cp.cuda.memory.OutOfMemoryError(1, 0)
                    return empty(shape, *args, **kwargs)

                with (
                    self.subTest(target=target),
                    patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", cap),
                    patch.object(cp, "empty", side_effect=allocate),
                    patch.object(gpu, "_svdRows", wraps=gpu._svdRows) as rows,
                ):
                    out = gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(966))
                self.assertEqual(len(failed), 1)
                self.assertTrue(all(call.args[2] is None for call in rows.call_args_list))
                assertSvd(out, ref)
        finally:
            gpu._releaseCuda(cp)

    def test_likelihoods_do_not_use_packed_cache(self):
        cp = loadCupy()
        try:
            rng = np.random.default_rng(967)
            L = rng.dirichlet([0.4, 0.4, 0.4], (137, 53)).astype(np.float32)
            L[::7, ::5] = np.float32(1 / 3)
            G = kernels.likelihoodData(L)
            f = np.empty(137, dtype=np.float32)
            kernels.estimateFreq(G, f)
            T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
            cap = sum(T[x].nbytes for x in ("B", "X", "f")) + 137 * (T["L"] + 4)
            with patch.object(cp.cuda.runtime, "memGetInfo", return_value=(0, 8 << 30)):
                ref = gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(968))
            with (
                patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", cap),
                patch.object(gpu, "_svdRows", wraps=gpu._svdRows) as rows,
            ):
                out = gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(968))
            self.assertTrue(all(call.args[2] is None for call in rows.call_args_list))
            assertSvd(out, ref)
        finally:
            gpu._releaseCuda(cp)


if __name__ == "__main__":
    unittest.main()
