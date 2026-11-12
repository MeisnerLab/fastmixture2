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
    def test_fused_statistics_preserve_fp64_casts_sums_and_buffer_edges(self):
        cp = loadCupy()
        kern, _ = gpu._compileKernels(cp, 5, 128, ("add_stats32",))
        small = np.nextafter(np.float32(0), np.float32(1))
        vals = np.array([-0.0, 0.0, small, -small, 1e-30, -1e-30, 1e20, -1e20], np.float32)
        init = np.array([-0.0, 0.0, 1e-300, -1e-300, 1e200, -1e200, 1, -1])
        for ng, nh in ((1, 1), (65, 513), (76, 260)):
            x = cp.asarray(np.resize(vals, ng + nh + 9))
            g = cp.asarray(np.resize(init, ng + 5))
            h = cp.asarray(np.resize(init, nh + 7))
            gr, hr = g.get(), h.get()

            # Preserve the previous GPU cast, including its handling of FP32 subnormals
            ref = cp.empty(x.shape, dtype=cp.float64)
            cp.copyto(ref, x)
            ref, host = ref.get(), x.get()
            normal = (np.abs(host) >= np.finfo(np.float32).tiny) | (host == 0)
            np.testing.assert_array_equal(
                ref[normal].view(np.uint64), host.astype(float)[normal].view(np.uint64)
            )
            a, b = ref[3 : 3 + ng], ref[3 + ng : 3 + ng + nh]
            for first in (False, True, False, False, True):
                if first:
                    gr[1 : 1 + ng], hr[2 : 2 + nh] = a, b
                else:
                    gr[1 : 1 + ng] += a
                    hr[2 : 2 + nh] += b
                kern["add_stats32"](
                    ((ng + nh + 255) // 256 + 1,),
                    (256,),
                    (x[3:], np.int32(ng), np.int32(nh), g[1:], h[2:], np.int32(first)),
                )
                with self.subTest(gradient=ng, hessian=nh, first=first):
                    np.testing.assert_array_equal(g.get().view(np.uint64), gr.view(np.uint64))
                    np.testing.assert_array_equal(h.get().view(np.uint64), hr.view(np.uint64))
        gpu._releaseCuda(cp)

    def test_cast_outer_preserves_rounding_products_offsets_and_tails(self):
        cp = loadCupy()
        small = float(np.nextafter(np.float32(0), np.float32(1)))
        edge = np.array(
            [
                -0.0,
                0.0,
                small / 2,
                small,
                small * 1.5,
                1e-300,
                1e-40,
                0.5,
                0.5 + 2**-25,
                0.5 + 3 * 2**-25,
                1 - 2**-25,
                1,
            ]
        )
        for k in (17, 32, 64, 128):
            kern, _ = gpu._compileKernels(cp, k, 128, ("tile_outer32", "tile_cast_outer32"))
            for n in (1, 3, 139):
                with self.subTest(K=k, N=n):
                    rng = np.random.default_rng(166 + k + n)
                    x = rng.random((n, k))
                    x.reshape(-1)[::3] = np.resize(edge, x.size // 3 + bool(x.size % 3))
                    a = cp.empty(x.size + 1, cp.float64)[1:].reshape(x.shape)
                    a[:] = cp.asarray(x)
                    ref, out = (
                        cp.empty_like(a, dtype=cp.float32),
                        cp.empty_like(a, dtype=cp.float32),
                    )
                    zref = cp.empty((n, k * (k + 1) // 2), cp.float32)
                    z = cp.full_like(zref, cp.nan)
                    cp.copyto(ref, a, casting="unsafe")
                    kern["tile_outer32"]((n + 1,), (128,), (np.int32(n), ref, zref))
                    kern["tile_cast_outer32"]((n + 1,), (128,), (np.int32(n), a, out, z))
                    np.testing.assert_array_equal(
                        out.view(cp.uint32).get(), ref.view(cp.uint32).get()
                    )
                    np.testing.assert_array_equal(
                        z.view(cp.uint32).get(), zref.view(cp.uint32).get()
                    )
        gpu._releaseCuda(cp)

    def test_blas_outer_and_gemm_scratch_are_reused_without_stale_statistics(self):
        cp = loadCupy()
        rng = np.random.default_rng(925)
        M, N, K = 187, 173, 4
        P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
        G = rng.binomial(2, P @ Q.T).astype(np.uint8)
        G[::13, ::11] = 9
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
                self.assertEqual(used.count(W["t"].data.ptr), owners * sources)
                self.assertEqual(len(used), 3 * owners * sources)
                for i in range(0, len(used), 3):
                    self.assertGreater(used[i + 2], used[i + 1])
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
        W["m"], W["n"], W["qn"] = 79, 71, 71
        W["cast_outer"] = MagicMock(wraps=W["cast_outer"])
        W["outer32"] = MagicMock(wraps=W["outer32"])
        p, q = D["P"], D["Q"]
        for _ in range(2):
            P, Q = p.get(), q.get()
            states, copied = [], []
            W["cast_outer"].reset_mock()
            W["outer32"].reset_mock()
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
            self.assertEqual(copied.count(W["p32"].data.ptr), m)
            self.assertEqual(copied.count(W["q32"].data.ptr), n)
            self.assertEqual(W["cast_outer"].call_count, 2 * m * n)
            W["outer32"].assert_not_called()
            refs = []
            pr, qr = cp.empty_like(p), cp.empty_like(q)

            def separate(grid, block, args, outer=W["outer32"]):
                rows, x, cast, z = args
                copy(cast, x, casting="unsafe")
                outer((int(rows),), block, (rows, cast, z))

            def reference(D, x, out, q_side, g, h):
                refs.append((q_side, g.get(), h.get()))
                return solve(D, x, out, q_side, g, h)

            with (
                patch.dict(W, cast_outer=separate),
                patch.object(gpu, "_tiledSolve", side_effect=reference),
            ):
                D["map"](D, p, q, pr, qr, True)
            self.assertEqual(len(states), len(refs))
            for a, b in zip(states, refs):
                self.assertEqual(a[0], b[0])
                for x, z in zip(a[1:], b[1:]):
                    np.testing.assert_array_equal(x.view(np.uint64), z.view(np.uint64))
            for x, z in ((po, pr), (qo, qr)):
                np.testing.assert_array_equal(x.view(cp.uint64).get(), z.view(cp.uint64).get())
            assertValid(po.get(), aq)
            p, q = po, qo
        del D, W, p, q, po, qo, pr, qr
        gpu._releaseCuda(cp)


if __name__ == "__main__":
    unittest.main()
