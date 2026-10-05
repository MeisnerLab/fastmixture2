"""Regression tests for supervised CUDA checkpoints and rescue maps."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import assertValid, loadCupy, makeLikelihoodFixture, packGenotypes

from fastmixture2 import functions, gpu, kernels


### Build unconstrained ancestry rows with labels at both component limits
def fixture(K):
    g, G, P, Q = makeLikelihoodFixture(M=43, N=19, K=K)
    y = np.zeros(Q.shape[0], dtype=np.uint8)
    y[::5] = np.resize(np.array([1, K], dtype=np.uint8), y[::5].shape)
    return g, G, P, Q, y


### Restore labels with the actual CUDA normalization
def canonical(cp, Q, y):
    D = {"cp": cp, "np": np, "K": Q.shape[1]}
    gpu._prepareSupervision(D, y)
    q = cp.asarray(Q)
    gpu._superQ(D, q)
    return q.get()


### Check label invariants with real CUDA scores and CPU EM kernels
class CudaSupervisionTest(unittest.TestCase):
    def test_gl_initial_score_restores_labels_in_all_storage_modes(self):
        cp = loadCupy()
        for K in (3, 17):
            _, G, P, Q, y = fixture(K)
            ref = canonical(cp, Q, y)
            for fixed in (False, True):
                for stream in (False, True):
                    with self.subTest(K=K, fixed=fixed, stream=stream):
                        p, q = P.copy(), Q.copy()
                        D = (
                            gpu._likelihoodStreamedBackend(
                                cp, np, G, p, q, max_bytes=7 * G["data"][0].nbytes,
                                prefetch=False, exact=True, fixed=fixed,
                            )
                            if stream else gpu._likelihoodResidentBackend(
                                cp, np, G, p, q, fixed=fixed,
                            )
                        )
                        gpu._prepareOptimizer(D, y, fixed)
                        score, seen = D["likelihood"], []

                        def check(D, p, q):
                            x = q.get()
                            np.testing.assert_array_equal(x[y > 0], ref[y > 0])
                            if not seen:
                                np.testing.assert_array_equal(x[y == 0], Q[y == 0])
                            L = score(D, p, q)
                            seen.append(L)
                            return L

                        D["likelihood"] = check
                        run = {
                            "iter": 1, "tole": 0.0, "check": 10, "quiet": True,
                            "hybrid_warm_iterations": 0,
                        }
                        with patch.object(gpu, "_selectBackend", return_value=D):
                            res = gpu.likelihoodRun(
                                G, p, q, np.full(q.shape[0], 2.0 * p.shape[0]), y, run, fixed=fixed,
                            )
                        self.assertGreaterEqual(len(seen), 2)
                        self.assertAlmostEqual(
                            seen[0], kernels.loglikeMissing(G, P, ref), delta=2e-8,
                        )
                        self.assertAlmostEqual(
                            res["like"], kernels.loglikeMissing(G, p, q), delta=2e-8,
                        )
                        np.testing.assert_array_equal(q[y > 0], ref[y > 0])
                        if fixed:
                            np.testing.assert_array_equal(p, P)
                        assertValid(p, q)
                        del D
                        gpu._releaseCuda(cp)

    def test_gl_rejected_warmup_restores_cuda_labels_and_host_checkpoint(self):
        cp = loadCupy()
        for K in (3, 17):
            _, G, P, Q, y = fixture(K)
            ref = canonical(cp, Q, y)
            for fixed in (False, True):
                with self.subTest(K=K, fixed=fixed):
                    D = gpu._likelihoodResidentBackend(cp, np, G, P, Q, fixed=fixed)
                    gpu._prepareOptimizer(D, y, fixed)
                    gpu._superQ(D, D["Q"])
                    p, q = D["P"], D["Q"]
                    score, seen = D["likelihood"], []
                    L = score(D, p, q)
                    D["batch_map"] = MagicMock(wraps=D["batch_map"])

                    def reject(D, p, q):
                        seen.append(score(D, p, q))
                        return L - 1.0

                    D["likelihood"] = reject
                    run = {
                        "batches": 3, "hybrid_min_block_markers": 1,
                        "hybrid_warm_iterations": 1, "quiet": True,
                    }
                    out = gpu._miniBatchWarm(
                        np, D, p, q, D["p1"], D["p2"], D["q1"], D["q2"],
                        P, Q, np.random.default_rng(61), L, run, fixed,
                    )
                    self.assertEqual(out, L)
                    self.assertEqual(D["batch_map"].call_count, 3)
                    self.assertEqual(len(seen), 1)
                    self.assertTrue(np.isfinite(seen[0]))
                    np.testing.assert_array_equal(p.get(), P)
                    np.testing.assert_array_equal(q.get(), ref)
                    assertValid(p.get(), q.get())
                    del D, p, q
                    gpu._releaseCuda(cp)

    def test_cpu_em_rescue_restores_both_candidates_before_cuda_scores(self):
        cp = loadCupy()
        for K in (8, 128):
            g, gl, P, Q, y = fixture(K)
            ref = canonical(cp, Q, y)
            for likelihood in (False, True):
                G = gl if likelihood else packGenotypes(g)
                for fixed in (False, True):
                    with self.subTest(K=K, gl=likelihood, fixed=fixed):
                        build = (
                            gpu._likelihoodResidentBackend if likelihood else gpu._residentBackend
                        )
                        D = build(cp, np, G, P, ref, fixed=fixed)
                        gpu._prepareOptimizer(D, y, fixed)
                        p, q = D["P"], D["Q"]
                        p1, p2, q1, q2 = (D[x] for x in ("p1", "p2", "q1", "q2"))
                        pr, qr = P.copy(), ref.copy()
                        a, b = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
                        c, d = np.empty_like(Q), np.empty_like(Q)
                        functions.quasi(G, pr, qr, np.zeros_like(Q), a, b, c, d, y)
                        qr, d = canonical(cp, qr, y), canonical(cp, d, y)
                        if fixed:
                            bad = ref.copy()
                            functions.quasi(
                                G, P, bad, np.zeros_like(Q), None, None,
                                np.empty_like(Q), np.empty_like(Q),
                            )
                            self.assertGreater(np.max(np.abs(bad[y == 0] - qr[y == 0])), 1e-8)
                        want = ((P if fixed else pr, qr), (P if fixed else b, d))
                        score, seen = D["likelihood"], []
                        L = score(D, p, q)

                        def check(D, p, q):
                            a, b = want[len(seen)]
                            ph, qh = p.get(), q.get()
                            np.testing.assert_array_equal(qh[y > 0], ref[y > 0])
                            np.testing.assert_allclose(
                                qh[y == 0], b[y == 0], atol=2e-15, rtol=2e-14,
                            )
                            np.testing.assert_allclose(ph, a, atol=2e-15, rtol=2e-14)
                            out = score(D, p, q)
                            self.assertAlmostEqual(out, kernels.loglikeMissing(G, a, b), delta=2e-8)
                            seen.append(out)
                            return out

                        D["likelihood"] = check
                        out = gpu._cpuEmProposal(
                            D, G, P, p, q, p1, p2, q1, q2, L, y, fixed, float("inf"),
                        )
                        self.assertEqual(len(seen), 2)
                        first = kernels.scoreImproves(seen[0], L) and seen[0] >= seen[1]
                        self.assertEqual(out, (seen[0] if first else seen[1], first))
                        np.testing.assert_array_equal(p.get(), P)
                        np.testing.assert_array_equal(q.get(), ref)
                        assertValid(P if fixed else p1.get(), q1.get())
                        assertValid(P if fixed else p2.get(), q2.get())
                        del D, p, q, p1, p2, q1, q2
                        gpu._releaseCuda(cp)


if __name__ == "__main__":
    unittest.main()
