"""Regression tests for tiled CPU kernels."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fastmixture2 import defaults, functions, kernels, shared, sqp


### Encode a decoded matrix as PLINK BED bytes
def packed(G):
    M, N = G.shape
    B = np.zeros((M, (N + 3) // 4), dtype=np.uint8)
    codes = np.array([3, 2, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.uint8)
    for i in range(4):
        values = codes[G[:, i::4]]
        B[:, : values.shape[1]] |= values << (2 * i)
    return kernels.packedGenotypes(B, N)


### Build deterministic EM inputs for each storage layout
def makeEmFixture(kind, M, N, K):
    rng = np.random.default_rng(7301)
    G = rng.integers(0, 3, (M, N), dtype=np.uint8)
    G[::7, ::9] = 9
    if kind == "packed":
        G = packed(G)
    elif kind == "likelihood":
        L = rng.random((M, N, 3), dtype=np.float32)
        L /= L.sum(axis=2, keepdims=True)
        L[::5, ::3] = np.float32(1 / 3)
        G = kernels.likelihoodData(L, check=False)
    return G, rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N), rng


### Compare tiled CPU maps across storage layouts
class CpuScalingTest(unittest.TestCase):
    def test_tiled_em_matches_marker_reduction(self):
        for K in (2, 5, 10, 16, 17, 128, 255):
            with self.subTest(K=K):
                for kind in ("packed", "decoded", "likelihood"):
                    with self.subTest(kind=kind):
                        G, P, Q, rng = makeEmFixture(kind, 259, 73, K)
                        ids = rng.permutation(P.shape[0]).astype(np.uint32)[:139]
                        weights = rng.integers(1, 5, ids.shape, dtype=np.uint32)
                        for masked in (False,) if kind == "decoded" else (False, True):
                            X = kernels.foldView(G, 0, 5, 1881) if masked else G
                            for fn in (
                                "accelP",
                                "batchP",
                                "batchW",
                                "stepQ",
                                "stepBatchQ",
                                "stepBatchW",
                            ):
                                initial = rng.random(Q.shape)
                                results = []
                                for threshold in (10**9, 0):
                                    p1, t = P.copy(), initial.copy()
                                    args = [P, Q, t] if fn.startswith("step") else [P, p1, Q, t]
                                    if "batch" in fn.lower():
                                        args.append(ids)
                                    if fn.endswith("W"):
                                        args.append(weights)
                                    with patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold):
                                        getattr(kernels, fn)(X, *args)
                                    results.append((p1, t))
                                np.testing.assert_allclose(
                                    results[0][0], results[1][0], atol=1e-12, rtol=2e-13
                                )
                                np.testing.assert_allclose(
                                    results[0][1], results[1][1], atol=1e-10, rtol=2e-13
                                )

    def test_tiled_em_handles_readonly_storage_and_both_tile_tails(self):
        for kind in ("packed", "decoded", "likelihood"):
            with self.subTest(kind=kind):
                with tempfile.TemporaryDirectory() as directory:
                    tmp_path = Path(directory)
                    G, P, Q, _ = makeEmFixture(kind, 259, 16417, 16)
                    data = G if kind == "decoded" else G["data"]
                    np.save(tmp_path / "data.npy", data)
                    mapped = np.load(tmp_path / "data.npy", mmap_mode="r")
                    if kind == "decoded":
                        X = mapped
                    else:
                        X = {**G, "data": mapped, "mapped": True}
                        X = kernels.foldView(X, 1, 3, 1881)
                    results = []
                    for threshold in (10**9, 0):
                        p, t = P.copy(), np.zeros_like(Q)
                        with patch.object(defaults, "EM_TILED_MIN_SAMPLES", threshold):
                            kernels.accelP(X, P, p, Q, t)
                        results.append((p, t))
                    np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-12, rtol=2e-13)
                    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-10, rtol=2e-13)

    def test_likelihood_fold_counts_include_flat_entries_only_with_training_support(self):
        M, N, folds, seed = 41, 19, 3, 1881
        L = np.full((M, N, 3), np.float32(1 / 3), dtype=np.float32)
        L[0, ::3] = (0.8, 0.1, 0.1)
        L[-1, 1::3] = (0.8, 0.1, 0.1)
        observed = np.zeros((M, N), dtype=np.uint8)
        informative = np.any(L != np.float32(1 / 3), axis=2)
        for fold in range(folds):
            masked, _ = kernels.maskFold(observed, fold, folds, seed)
            training = masked != 9
            expected = 2.0 * training.sum(axis=0)
            expected[~np.any(informative & training, axis=0)] = 0.0
            actual = np.empty(N)
            shared.countLikelihoodFold(L, actual, fold, folds, seed)
            np.testing.assert_array_equal(actual, expected)

    def test_tiled_likelihood_em_retains_empty_training_marker(self):
        G = kernels.likelihoodData(np.array([[[0.8, 0.1, 0.1]]], dtype=np.float32))
        P = np.array([[0.2, 0.4, 0.7]])
        Q = np.array([[0.2, 0.3, 0.5]])
        for fold in range(3):
            X, count = kernels.maskFold(G, fold, 3, 1881)
            if count[0] != 0:
                continue
            p, t = P.copy(), np.ones_like(Q)
            with patch.object(defaults, "EM_TILED_MIN_SAMPLES", 0):
                kernels.accelP(X, P, p, Q, t)
                kernels.stepQ(X, P, Q, t)
            np.testing.assert_array_equal(p, P)
            np.testing.assert_array_equal(t, 1.0)
            break
        else:
            self.fail("Expected one fold to hold out the only observation")

    def test_streamed_q_tiles_match_sample_scans_with_masks_and_tails(self):
        for K in (2, 16, 17):
            with self.subTest(K=K):
                with tempfile.TemporaryDirectory() as directory:
                    tmp_path = Path(directory)
                    G, P, Q, _ = makeEmFixture("packed", 1031, 1021, K)
                    np.save(tmp_path / "genotypes.npy", G["data"])
                    G["data"] = np.load(tmp_path / "genotypes.npy", mmap_mode="r")
                    G["mapped"] = True
                    for mixed in (False, True) if K <= 16 else (False,):
                        X = G if mixed else kernels.foldView(G, 1, 3, 1881)
                        expected = np.empty_like(Q)
                        functions.sqpMap(
                            X, P, Q, None, expected, functions.sqpState(P, Q, fixed=True)
                        )
                        actual = np.empty_like(Q)
                        S = functions.sqpState(P, Q, stream_q=True, fixed=True, q32=mixed)
                        functions._sqpQStreamPacked(X, P, Q, actual, S, q32=mixed)
                        np.testing.assert_allclose(
                            actual, expected, atol=3e-5 if mixed else 2e-12, rtol=1e-7
                        )

    def test_likelihood_q_tiles_match_sample_scans_with_masks_and_tails(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            G, P, Q, _ = makeEmFixture("likelihood", 1031, 1021, 16)
            np.save(tmp_path / "likelihoods.npy", G["data"])
            L = np.load(tmp_path / "likelihoods.npy", mmap_mode="r")
            S = functions.sqpState(P, Q, stream_q=True, fixed=True)
            expected, actual = np.empty_like(Q), np.empty_like(Q)
            H = np.empty((Q.shape[0], Q.shape[1], Q.shape[1]))
            grad = np.empty_like(Q)
            sqp.updateLikelihoodQ(L, Q, expected, P, H, grad, S["B"], 0.02, 0, 0, 1, 3, 1881)
            sqp.updateLikelihoodQStream(
                L, Q, actual, P, S["hq"], S["gq"], S["B"], 0.02, 0, 0, 1, 3, 1881
            )
            np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
