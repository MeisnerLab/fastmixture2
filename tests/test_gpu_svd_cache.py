"""Check bounded centered-tile reuse in CUDA initialization."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import loadCupy, packGenotypes

from fastmixture2 import defaults, gpu, kernels


### Check the actual cached and streamed CUDA SVD paths
class SvdCacheTest(unittest.TestCase):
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
