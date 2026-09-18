"""Weighted CUDA bootstrap parity and acceptance tests."""

__author__ = "Jonas Meisner"

import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import bootstrapStep, loadCupy, packGenotypes

from fastmixture2 import functions, gpu, kernels


### Check weighted maps, safeguards and online CUDA uncertainty
class CudaBootstrapTest(unittest.TestCase):
    def test_cuda_bootstrap_retries_bounded_streaming_after_oom(self):
        G = packGenotypes(np.zeros((13, 9), np.uint8))
        P, Q = np.full((13, 3), 0.4), np.full((9, 3), 1.0 / 3.0)
        pool = SimpleNamespace(free_all_blocks=MagicMock())
        cuda = SimpleNamespace(
            Device=lambda: SimpleNamespace(id=0),
            runtime=SimpleNamespace(memGetInfo=lambda: (1 << 30, 2 << 30)),
            memory=SimpleNamespace(OutOfMemoryError=MemoryError),
        )
        seen = []

        def upload(x):
            if x is G["data"]:
                raise MemoryError("resident data")
            return np.asarray(x)

        def indices(n, dtype):
            seen.append(n)
            if n > 3:
                raise MemoryError("tile indices")
            return np.arange(n, dtype=dtype)

        cp = SimpleNamespace(
            cuda=cuda,
            empty=np.empty,
            empty_like=np.empty_like,
            zeros_like=np.zeros_like,
            asarray=upload,
            arange=indices,
            uint32=np.uint32,
            float64=np.float64,
            get_default_memory_pool=lambda: pool,
            RawModule=lambda **kw: SimpleNamespace(get_function=lambda name: name),
        )
        with patch.dict(gpu._CUDA_MODULES, {}, clear=True), patch.object(gpu, "_prepareAux"):
            D = gpu._bootBackend(cp, np, G, P, Q, None, {})
        self.assertNotIn("G", D)
        self.assertNotIn("s", D)
        self.assertEqual(seen, [13, 6, 3])
        self.assertEqual(D["B"].shape, (3, 3))
        self.assertEqual(D["H"].nbytes, D["B"].nbytes)
        self.assertEqual(pool.free_all_blocks.call_count, 3)

    def test_cuda_bootstrap_validates_before_loading_cupy(self):
        G = packGenotypes(np.zeros((13, 9), np.uint8))
        P, Q = np.full((13, 3), 0.4), np.full((9, 3), 1.0 / 3.0)
        rng = np.random.default_rng(1)
        with patch.object(gpu, "_loadCupy", side_effect=AssertionError("loaded CUDA")):
            with self.assertRaisesRegex(ValueError, "at least two"):
                gpu.bootRun(G, P, Q, None, rng, {"boot": 1})
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                gpu.bootRun(kernels.foldView(G, 0, 2, 7), P, Q, None, rng, {"boot": 2})
            with self.assertRaisesRegex(ValueError, "float64"):
                gpu.bootRun(G, P.astype(np.float32), Q, None, rng, {"boot": 2})

    def test_cuda_bootstrap_keeps_the_best_finite_proposal(self):
        cases = (
            ((np.nan,), 0, -100.0),
            ((-110.0, -105.0, -120.0), 0, -100.0),
            ((-90.0, np.nan), 1, -90.0),
            ((-90.0, -95.0), 1, -90.0),
            ((-90.0, -80.0, np.nan), 2, -80.0),
            ((-90.0, -80.0, -85.0), 2, -80.0),
            ((-90.0, -80.0, -70.0), 3, -70.0),
        )
        for fixed in (False, True):
            for scores, accepted, want in cases:
                with self.subTest(fixed=fixed, scores=scores):
                    D = {"cp": np, "fixed": fixed, "u": np.arange(2)}
                    for name in ("P", "P1", "P2", "Q", "Q1", "Q2"):
                        D[name] = np.zeros((2, 2))
                    vals, maps = iter(scores), 0

                    def scan(D, p, q, p1=None, q1=None):
                        nonlocal maps
                        if q1 is None:
                            return next(vals)
                        maps += 1
                        q1.fill(maps)
                        if p1 is not None:
                            p1.fill(maps)

                    def extrapolate(D, p, p1, p2, q, q1, q2):
                        q1.fill(3)
                        if p1 is not None:
                            p1.fill(3)

                    with (
                        patch.object(gpu, "_bootScan", side_effect=scan),
                        patch.object(gpu, "_bootQN", side_effect=extrapolate),
                    ):
                        self.assertEqual(gpu._bootStep(D, -100.0), want)
                    np.testing.assert_array_equal(D["Q"], accepted)
                    np.testing.assert_array_equal(D["P"], 0 if fixed else accepted)

    def test_cuda_weighted_maps_and_refits_match_cpu_when_available(self):
        cp = loadCupy()
        rng = np.random.default_rng(918)
        M, N = 37, 19
        geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
        geno[::7, ::5] = 9
        gl = rng.dirichlet([0.2, 0.5, 0.3], (M, N)).astype(np.float32)
        gl[::7, ::5] = np.float32(1.0 / 3.0)
        gl[1, :3] = [[0, 0, 1], [1, 0, 0], [1e-30, 1, 0]]
        u, w = functions.bootWeights(M, 4, rng)
        for G in (packGenotypes(geno), kernels.likelihoodData(gl)):
            for K in (2, 3, 8, 16):
                P = rng.uniform(0.05, 0.95, (M, K))
                Q = rng.dirichlet(np.ones(K), N)
                for fixed in (False, True):
                    p_ref, q_ref = P.copy(), Q.copy()
                    L_ref = bootstrapStep(G, p_ref, q_ref, u, w, fixed)
                    p1, q1, t = np.empty_like(P), np.empty_like(Q), np.zeros_like(Q)
                    if fixed:
                        kernels.stepBatchW(G, P, Q, t, u, w)
                    else:
                        kernels.batchW(G, P, p1, Q, t, u, w)
                    kernels.accelQ(Q, q1, t, M)
                    for stream in (False, True):
                        with self.subTest(
                            gl=kernels.isLikelihood(G), K=K, fixed=fixed, stream=stream
                        ):
                            run = {"fixed": fixed}
                            if stream:
                                run["boot_bytes"] = 5 * G["data"][0].nbytes
                            D = gpu._bootBackend(cp, np, G, P, Q, None, run)
                            self.assertEqual("G" in D, not stream)
                            D["u"] = u
                            if "s" in D:
                                D["s"][: len(u)].set(u)
                            D["w"][: len(u)].set(w)
                            p = D["P"][: len(u)]
                            p.set(P[u])
                            cp.copyto(D["Q"], D["Q0"])
                            out = None if fixed else D["P1"][: len(u)]
                            gpu._bootScan(D, p, D["Q"], out, D["Q1"])
                            np.testing.assert_allclose(
                                cp.asnumpy(D["Q1"]), q1, atol=2e-12, rtol=2e-12
                            )
                            if not fixed:
                                np.testing.assert_allclose(
                                    cp.asnumpy(out), p1[u], atol=2e-12, rtol=2e-12
                                )
                            L0 = gpu._bootScan(D, p, D["Q"])
                            self.assertAlmostEqual(
                                L0, kernels.loglikeWeighted(G, P, Q, u, w), places=9
                            )
                            L = gpu._bootStep(D, L0)
                            self.assertGreaterEqual(L, L0)
                            self.assertAlmostEqual(L, L_ref, places=8)
                            np.testing.assert_allclose(
                                cp.asnumpy(p), p_ref[u], atol=2e-10, rtol=2e-10
                            )
                            np.testing.assert_allclose(
                                cp.asnumpy(D["Q"]), q_ref, atol=2e-10, rtol=2e-10
                            )
                            del p, out, D
        gpu._releaseCuda(cp)

    def test_cuda_bootstrap_uncertainty_matches_cpu_when_available(self):
        cp = loadCupy()
        rng = np.random.default_rng(919)
        M, N, K = 41, 23, 3
        P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
        geno = rng.binomial(2, P @ Q.T).astype(np.uint8)
        geno[::5, ::7] = 9
        gl = rng.dirichlet([0.3, 0.3, 0.3], (M, N)).astype(np.float32)
        gl[::5, ::7] = np.float32(1.0 / 3.0)
        y = np.zeros(N, np.uint8)
        y[:3] = [1, 2, 3]
        kernels.superQ(Q, y)
        p0, q0 = P.copy(), Q.copy()
        for G in (packGenotypes(geno), kernels.likelihoodData(gl)):
            for fixed in (False, True):
                for n_it in (3, 12):
                    run = {
                        "boot": 4,
                        "block": 5,
                        "fixed": fixed,
                        "boot_iter": n_it,
                        "chrom": ((0, 19), (19, M)),
                    }
                    with redirect_stdout(StringIO()):
                        ref = functions.bootRun(G, P, Q, y, np.random.default_rng(920), run)
                    for stream in (False, True):
                        with self.subTest(
                            gl=kernels.isLikelihood(G), fixed=fixed, iterations=n_it, stream=stream
                        ):
                            cfg = {**run, "gpu": True}
                            if stream:
                                cfg["boot_bytes"] = 7 * G["data"][0].nbytes
                            with redirect_stdout(StringIO()) as out:
                                se = functions.bootRun(G, P, Q, y, np.random.default_rng(920), cfg)
                            self.assertIn(
                                "CUDA (streamed)" if stream else "CUDA (resident)", out.getvalue()
                            )
                            np.testing.assert_allclose(se, ref, atol=2e-8, rtol=2e-7)
                            np.testing.assert_array_equal(se[:3], 0)
                            np.testing.assert_array_equal(P, p0)
                            np.testing.assert_array_equal(Q, q0)
        gpu._releaseCuda(cp)


if __name__ == "__main__":
    unittest.main()
