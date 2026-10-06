"""Check invariant CUDA statistics reuse against independent arithmetic."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import assertValid, loadCupy, packGenotypes

from fastmixture2 import gpu


### Derive full called-genotype statistics independently in float64
def statistics(G, P, Q, q_side):
    prob = np.clip(P @ Q.T, 1e-5, 1.0 - 1e-5)
    s = G / prob - (2.0 - G) / (1.0 - prob)
    w = G / prob**2 + (2.0 - G) / (1.0 - prob) ** 2
    s[G == 9], w[G == 9] = 0.0, 0.0
    x = P if q_side else Q
    i, j = np.triu_indices(x.shape[1])
    g = (s.T if q_side else s) @ x
    h = (w.T if q_side else w) @ (x[:, i] * x[:, j])
    return g, h


class StatisticsCudaTest(unittest.TestCase):
    def test_blas_outer_and_gemm_scratch_are_reused_without_stale_statistics(self):
        cp = loadCupy()
        rng = np.random.default_rng(925)
        M, N, K = 187, 173, 4
        P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
        G = rng.binomial(2, P @ Q.T).astype(np.uint8)
        G[::13, ::11] = 9
        with patch.object(gpu, "_useBlas", return_value=True):
            D = gpu._residentBackend(cp, np, packGenotypes(G), P, Q, mixed=True)
        W = D["blas"]
        solve, matmul = W["solve_p"], cp.matmul
        W["outer"] = MagicMock(wraps=W["outer"])
        out = cp.empty_like(D["P"])
        for n in (N, 71):
            W["m"], W["n"] = 79, n
            for _ in range(2):
                Q = rng.dirichlet(np.ones(K), N)
                q = cp.asarray(Q)
                states, used = [], []
                W["outer"].reset_mock()

                def record(grid, block, args):
                    states.append((args[2].get(), args[3].get()))
                    return solve(grid, block, args)

                def multiply(a, b, **kw):
                    dst = kw.get("out")
                    self.assertIsNotNone(dst)
                    used.append(dst.data.ptr)
                    return matmul(a, b, **kw)

                W["solve_p"] = record
                with self.subTest(columns=n), patch.object(cp, "matmul", side_effect=multiply):
                    gpu._blasMap(D, D["P"], q, out, False)
                gr, hr = statistics(G, P, Q, False)
                for a, ref in enumerate((gr, hr)):
                    got = np.concatenate([x[a] for x in states])
                    np.testing.assert_allclose(got, ref, atol=3e-3, rtol=5e-5)
                owners = (M + W["m"] - 1) // W["m"]
                sources = (N + n - 1) // n
                self.assertEqual(W["outer"].call_count, 1 if n == N else owners * sources)
                self.assertIn(W["g"].data.ptr, used)
                self.assertIn(W["h"].data.ptr, used)
                assertValid(out.get(), Q)
        del D, W, out, q
        gpu._releaseCuda(cp)

    def test_tiled_owner_conversions_preserve_q_and_p_statistics_after_updates(self):
        cp = loadCupy()
        rng = np.random.default_rng(926)
        M, N, K = 187, 173, 17
        P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
        G = rng.binomial(2, P @ Q.T).astype(np.uint8)
        G[::13, ::11] = 9
        D = gpu._tiledBackend(cp, np, packGenotypes(G), P, Q)
        W, solve, copy = D["tiled"], gpu._tiledSolve, cp.copyto
        W["m"], W["n"] = 79, 71
        p, q = D["P"], D["Q"]
        for _ in range(2):
            P, Q = p.get(), q.get()
            states, copied = [], []
            po, qo = cp.empty_like(p), cp.empty_like(q)

            def record(D, x, out, q_side, g, h):
                states.append((q_side, g.get(), h.get()))
                return solve(D, x, out, q_side, g, h)

            def convert(dst, src, **kw):
                copied.append(dst.data.ptr)
                return copy(dst, src, **kw)

            with (
                patch.object(gpu, "_tiledSolve", side_effect=record),
                patch.object(cp, "copyto", side_effect=convert),
            ):
                D["map"](D, p, q, po, qo, True)
            aq = qo.get()
            for side in (True, False):
                gr, hr = statistics(G, P, Q if side else aq, side)
                for a, ref in enumerate((gr, hr), 1):
                    got = np.concatenate([x[a] for x in states if x[0] == side])
                    np.testing.assert_allclose(got, ref, atol=3e-3, rtol=5e-5)
            m, n = (M + W["m"] - 1) // W["m"], (N + W["n"] - 1) // W["n"]
            self.assertEqual(copied.count(W["p32"].data.ptr), m * n + m)
            self.assertEqual(copied.count(W["q32"].data.ptr), m * n + n)
            assertValid(po.get(), aq)
            p, q = po, qo
        del D, W, p, q, po, qo
        gpu._releaseCuda(cp)


if __name__ == "__main__":
    unittest.main()
