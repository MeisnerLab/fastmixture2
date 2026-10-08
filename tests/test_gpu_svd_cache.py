"""Check bounded centered-tile reuse in CUDA initialization."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import loadCupy, packGenotypes, writeBeagle

from fastmixture2 import defaults, gpu, kernels, utils


### Check the actual cached and streamed CUDA SVD paths
class SvdCacheTest(unittest.TestCase):
    def test_single_population_cached_frequencies_skip_svd_storage(self):
        cp = loadCupy()
        try:
            rng = np.random.default_rng(955)
            L = rng.dirichlet([0.4, 0.4, 0.4], (31, 257)).astype(np.float32)
            G = kernels.likelihoodData(L)
            f = np.linspace(0.2, 0.8, 31, dtype=np.float32)
            for cached in (False, True):
                X = {**G, "freq": f} if cached else G
                with (
                    self.subTest(cached=cached),
                    patch.object(gpu, "_svdTiles", side_effect=AssertionError("SVD allocated")),
                ):
                    p, q = gpu.initializeUnsupervised(
                        X, 1, np.random.default_rng(956), f=None if cached else f
                    )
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
                with patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", 0):
                    ref = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(958))
                out = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(958))
                for a, b in zip(out, ref, strict=True):
                    np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-6)

    def test_cache_obeys_workspace_and_device_reserve(self):
        cp = loadCupy()
        rng = np.random.default_rng(959)
        G = packGenotypes(rng.integers(0, 3, (137, 53), dtype=np.uint8))
        f = np.empty(137, dtype=np.float32)
        kernels.estimateFreq(G, f)
        T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
        size = 4 * 137 * 53
        cap = size + sum(T[x].nbytes for x in ("B", "X", "f"))
        for budget, free, expected in ((cap, 8 << 30, 1), (cap - 1, 8 << 30, 3), (cap, 0, 3)):
            with (
                self.subTest(budget=budget, free=free),
                patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", budget),
                patch.object(cp.cuda.runtime, "memGetInfo", return_value=(free, 8 << 30)),
                patch.object(gpu, "_svdRows", wraps=gpu._svdRows) as rows,
            ):
                gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(960))
            raw = sum(len(call.args) < 3 or call.args[2] is None for call in rows.call_args_list)
            self.assertEqual(raw, expected)

    def test_cache_allocation_failure_preserves_streamed_svd(self):
        cp = loadCupy()
        rng = np.random.default_rng(961)
        G = packGenotypes(rng.integers(0, 3, (137, 53), dtype=np.uint8))
        f = np.empty(137, dtype=np.float32)
        kernels.estimateFreq(G, f)
        T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
        with patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", 0):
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
        for a, b in zip(out, ref, strict=True):
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
