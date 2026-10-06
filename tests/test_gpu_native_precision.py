"""Check fused native CUDA maps against CPU BLAS in both precisions."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np
from helpers import assertValid, loadCupy, packGenotypes

from fastmixture2 import functions, gpu, kernels


### Build full-rank panels with interior and near-pure ancestry rows
def fixture(K, gl):
    rng = np.random.default_rng(967 + K)
    M, N = 257, 53
    p = rng.uniform(0.1, 0.9, (M, K))
    q = rng.dirichlet(np.ones(K), N)
    q[:K] = np.eye(K)
    np.clip(q, 1e-5, 1.0 - 1e-5, out=q)
    q /= q.sum(axis=1, keepdims=True)
    x = rng.binomial(2, p @ q.T).astype(np.uint8)
    x[::13, ::11] = 9
    if not gl:
        return packGenotypes(x), p, q
    L = np.full((M, N, 3), 0.01, np.float32)
    for i in range(3):
        L[..., i][x == i] = 0.98
    L[x == 9] = np.float32(1 / 3)
    L[::17, ::7] = [0.49, 0.02, 0.49]
    return kernels.likelihoodData(L), p, q


class NativePrecisionCudaTest(unittest.TestCase):
    def _checkMaps(self, gl):
        cp = loadCupy()
        for K in range(2, 17):
            G, p, q = fixture(K, gl)
            pr, qr = np.empty_like(p), np.empty_like(q)
            functions.sqpMap(G, p, q, pr, qr, functions.sqpState(p, q))
            self.assertGreater(np.max(np.abs(pr - p)), 1e-5)
            self.assertGreater(np.max(np.abs(qr - q)), 1e-5)
            if gl:
                D = gpu._likelihoodResidentBackend(cp, np, G, p, q, mixed=True)
            else:
                # Compare native maps directly without cuBLAS or optimizer rescue
                with patch.object(gpu, "_useBlas", return_value=False):
                    D = gpu._residentBackend(cp, np, G, p, q, mixed=True)
                self.assertIsNone(D["blas"])
            po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
            fn, q_fn = (D["sqp"], D["sqp_q"]) if gl else (D["map"], D["map_q"])
            for mixed in (False, True):
                with self.subTest(K=K, gl=gl, mixed=mixed):
                    tol = 2e-4 if mixed else 2e-10
                    q_fn(D, D["P"], D["Q"], qo, mixed)
                    aq = qo.get()
                    np.testing.assert_allclose(aq, qr, atol=tol, rtol=tol)
                    fn(D, D["P"], D["Q"], po, qo, mixed)
                    ap, bq = po.get(), qo.get()
                    np.testing.assert_array_equal(bq, aq)
                    np.testing.assert_allclose(ap, pr, atol=tol, rtol=tol)
                    assertValid(ap, bq)
                    if gl:
                        self.assertGreaterEqual(bq.min(), 1e-5 - 1e-13)
                    np.testing.assert_array_equal(D["P"].get(), p)
                    np.testing.assert_array_equal(D["Q"].get(), q)
            del D, po, qo
        gpu._releaseCuda(cp)

    def test_called_native_maps_match_cpu_blas(self):
        self._checkMaps(False)

    def test_likelihood_native_maps_match_cpu_blas(self):
        self._checkMaps(True)


if __name__ == "__main__":
    unittest.main()
