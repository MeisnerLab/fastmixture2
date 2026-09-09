"""Regression tests for called-genotype CUDA kernels."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from helpers import _unpack, assertValid, loadCupy, makeFixture, packGenotypes, writePlink

from fastmixture2 import fastmixture2 as application
from fastmixture2 import functions, kernels
from fastmixture2.kernels import maskFold, packedGenotypes
from fastmixture2.main import buildParser

M, N, K, G, P, Q, BLOCK = makeFixture()


### Compare called-genotype CUDA and CPU results
class CudaCalledTest(unittest.TestCase):
    def test_cuda_high_k_statistics_match_cpu_when_available(self):
        cp = loadCupy()
        from fastmixture2 import gpu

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
        from fastmixture2 import gpu

        rng = np.random.default_rng(20260901)
        for K in range(2, 10):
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
        np.testing.assert_almost_equal(kernels.loglikeMissing(packed, p, q), res["like"], decimal=8)
        assertValid(p, q)
        cp.get_default_memory_pool().free_all_blocks()

    def test_cuda_cv_kernels_match_cpu_when_available(self):
        cp = loadCupy()
        from fastmixture2 import gpu

        geno = G[:37, :19].copy()
        geno[::7, ::5] = 9
        packed = packGenotypes(geno)
        fold, folds, seed = 2, 5, 7219873
        expected, expected_nrm = maskFold(packed, fold, folds, seed)
        view = kernels.foldView(packed, fold, folds, seed)
        p, q = P[:37].copy(), Q[:19].copy()
        expected_dev = kernels.devianceFold(packed, p, q, fold, folds, seed)

        resident = gpu._residentBackend(cp, np, view, p, q)
        actual = packedGenotypes(cp.asnumpy(resident["G"]), 19)
        np.testing.assert_array_equal(_unpack(actual), _unpack(expected))
        np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(resident)), expected_nrm)
        actual_dev = gpu._foldDeviance(resident, resident["P"], resident["Q"])
        np.testing.assert_almost_equal(actual_dev[0], expected_dev[0], decimal=8)
        self.assertEqual(actual_dev[1], expected_dev[1])

        streamed = gpu._streamedBackend(
            cp, np, view, p, q, max_bytes=2 * packed["data"].shape[1], prefetch=False
        )
        np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(streamed)), expected_nrm)
        actual_dev = gpu._foldDeviance(streamed, streamed["P"], streamed["Q"])
        np.testing.assert_almost_equal(actual_dev[0], expected_dev[0], decimal=8)
        self.assertEqual(actual_dev[1], expected_dev[1])
        cp.get_default_memory_pool().free_all_blocks()

    def test_cuda_bootstrap_handoff_when_available(self):
        cp = loadCupy()
        geno = G[:80, :40]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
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
                application.main(args)
            se = np.loadtxt(f"{out}.K3.s42.Q_se")
            self.assertEqual(se.shape, Q.shape)
            self.assertTrue(np.all(np.isfinite(se)))
        cp.get_default_memory_pool().free_all_blocks()

    def test_cuda_called_modes_are_monotone_when_available(self):
        cp = loadCupy()
        from fastmixture2 import gpu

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
