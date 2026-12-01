"""CUDA tests for streamed tiles, prefix caching, Q-spans, and CV fold kernels."""

__author__ = "Jonas Meisner"

import gc
import mmap
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from helpers import (
    _unpack,
    assertValid,
    cudaSession,
    foldMask,
    makeEmFixture,
    makeFixture,
    makeLargeFixture,
    makeLikelihoodFixture,
    packGenotypes,
    readonlyMemmap,
    referenceEmMap,
    referenceSqpStats,
)

from fastmixture2 import defaults, functions, gpu, kernels, shared
from fastmixture2.kernels import maskFold, packedGenotypes


### Check actual streamed CUDA kernels, pairs, Q-spans, and memory-mapped advice
class StreamedCudaTest(unittest.TestCase):
    def test_one_shard_reuses_scored_q_in_projection_and_unpaired_joint_fits(self):
        with cudaSession() as cp:
            for K, fixed, split in (
                (3, True, False),
                (5, True, False),
                (32, True, False),
                (32, True, True),
                (32, False, False),
            ):
                for gl in (False, True):
                    with self.subTest(K=K, gl=gl, fixed=fixed, split=split):
                        x, G, P, Q = makeLikelihoodFixture(139, 53, K)
                        if not gl:
                            G = packGenotypes(x)
                        Q *= 0.1
                        Q[:, 0] += 0.9
                        X = kernels.foldView(G, 1, 3, 491)
                        y = Q[-3:].copy()
                        build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                        ref = None
                        for reuse in (False, True):
                            D = build(
                                cp,
                                np,
                                X,
                                P,
                                Q,
                                max_bytes=19 * G["data"][0].nbytes,
                                prefetch=False,
                                fixed=fixed,
                                exact=True,
                                mixed=True,
                            )
                            gpu._prepareOptimizer(D, y, fixed)
                            if split:
                                D["tiled"]["qn"] = len(Q) // 2
                            p, q, p1, p2, q1, q2 = (
                                D[k] for k in ("P", "Q", "p1", "p2", "q1", "q2")
                            )
                            if not fixed:
                                self.assertLess(p2.size, D["tiled"]["m"] * (K + K * (K + 1) // 2))
                            L = D["likelihood"](D, p, q)
                            with patch.object(
                                gpu, "_backendTiles", wraps=gpu._backendTiles
                            ) as tiles:
                                for i in range(2):
                                    D["score_next"] = reuse and i == 0
                                    L1, first = gpu._sqpProposal(
                                        cp, D, p, q, p1, p2, q1, q2, D["Z"], L, True, fixed=fixed
                                    )
                                    self.assertGreater(L1, L)
                                    L = L1
                                    if first:
                                        if not fixed:
                                            p, p1 = p1, p
                                        q, q1 = q1, q
                                    else:
                                        if not fixed:
                                            p, p2 = p2, p
                                        q, q2 = q2, q
                            po, qo = p.get(), q.get()
                            if fixed:
                                np.testing.assert_array_equal(po, P)
                            np.testing.assert_array_equal(qo[-len(y) :], y)
                            if ref is None:
                                ref = tiles.call_count, L, po, qo
                            else:
                                self.assertEqual(tiles.call_count, ref[0] - int(not split))
                                self.assertEqual(L, ref[1])
                                np.testing.assert_array_equal(po, ref[2])
                                np.testing.assert_array_equal(qo, ref[3])
                            del D, p, q, p1, p2, q1, q2

    def test_wider_mixed_sample_tiles_preserve_pair_and_exact_maps(self):
        with cudaSession() as cp:
            G, P, Q, _ = makeEmFixture("packed", 67, 8195, 32)
            with patch.object(gpu, "_tiledRows", return_value=512):
                D = gpu._streamedBackend(
                    cp,
                    np,
                    G,
                    P,
                    Q,
                    max_bytes=3 * G["data"][0].nbytes,
                    prefetch=False,
                    exact=True,
                    mixed=True,
                )
            W = D["tiled"]
            self.assertEqual((W["m"], W["n"], W["n32"]), (3, 512, 4096))
            p, q = D["P"], D["Q"]
            p1, p2 = cp.empty_like(p), cp.empty_like(p)
            q1, q2 = cp.empty_like(q), cp.empty_like(q)
            step = D["map"]
            step(D, p, q, p1, q1, True)
            step(D, p1, q1, p2, q2, True)
            ref = p2.get(), q2.get()
            self.assertTrue(gpu._streamedPair(D, p, q, p1, p2, q1, q2))
            np.testing.assert_array_equal(p2.get(), ref[0])
            np.testing.assert_array_equal(q2.get(), ref[1])
            step(D, p, q, p1, q1)
            ref = p1.get(), q1.get()
            gpu._releaseMixed(D)
            self.assertEqual(("n32" in W, W["n"]), (False, 512))
            step(D, p, q, p2, q2)
            np.testing.assert_array_equal(p2.get(), ref[0])
            np.testing.assert_array_equal(q2.get(), ref[1])

    def test_native_and_tiled_streamed_pair_preserves_rotations_and_tails(self):
        with cudaSession() as cp:
            tiles = gpu._backendTiles
            for K in (1, 2, 3, 4, 5, 8, 9, 10, 16):
                for gl in (False, True):
                    M, N = (139, 141) if K <= 3 else (257, 141)
                    G, p0, q0, _ = makeEmFixture("likelihood" if gl else "packed", M, N, K)
                    if gl:
                        G["data"][3], G["data"][:, 4] = np.float32(1 / 3), np.float32(1 / 3)
                        if K >= 4:
                            G["data"][::17, ::19, 0] *= -1
                    else:
                        raw_g = _unpack(G)
                        raw_g[3], raw_g[:, 4] = 9, 9
                        G = packGenotypes(raw_g)
                    with tempfile.TemporaryDirectory() as dr:
                        src = readonlyMemmap(G["data"], dr, "panel.npy")
                        raw = np.asarray(src)
                        data = G["data"].copy()
                        X = (
                            kernels.likelihoodData(raw, check=False)
                            if gl
                            else packedGenotypes(raw, N, mapped=True)
                        )
                        X["mapped"] = True
                        if K <= 3:
                            X = kernels.foldView(X, 1, 3, 491)
                        build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                        use_fused = K >= 4 and gpu._useFused(2048, 1024, K)
                        with patch.object(gpu, "_useFused", return_value=use_fused):
                            D = build(
                                cp,
                                np,
                                X,
                                p0,
                                q0,
                                max_bytes=data.nbytes
                                if (not gl and K >= 4)
                                else 19 * data[0].nbytes,
                                prefetch=not gl and K >= 4,
                                exact=True,
                                mixed=True,
                            )
                        for key in ("G_cache", "cache_rows", "cache_ready"):
                            D.pop(key, None)
                        ny = 80 if K == 8 else 3
                        y = q0[-ny:].copy()
                        if K == 2:
                            y = np.zeros(N, dtype=np.uint8)
                            y[::7], y[1::7] = 1, 2
                        D = gpu._prepareOptimizer(D, y, False)
                        gpu._superQ(D, D["Q"])
                        self.assertFalse(D["G_host"].flags.writeable)
                        p, q, p1, p2, q1, q2 = (D[k] for k in ("P", "Q", "p1", "p2", "q1", "q2"))
                        if K <= 3:
                            self.assertNotIn("tiled", D)
                        else:
                            W = D["tiled"]
                            if gl:
                                for key in ("s", "w", "z", "t"):
                                    self.assertNotIn(key, W)
                                    self.assertEqual(W[key + "32"].dtype, cp.float32)
                            self.assertEqual((W["g"].dtype, W["h"].dtype), (cp.float64, cp.float64))
                            if not gl:
                                for x in (p1, p2, q1, q2):
                                    x.fill(cp.nan)
                                with patch.object(
                                    gpu, "_streamedQMap", side_effect=AssertionError("No scratch")
                                ):
                                    self.assertFalse(gpu._streamedPair(D, p, q, p1, p2, q1, q2))
                                for x in (p1, p2, q1, q2):
                                    self.assertTrue(np.isnan(x.get()).all())
                            W["g"].fill(cp.nan)
                            W["h"].fill(cp.nan)
                            D["chunk"] = 19
                            W["m"], W["n"] = min(32, p0.size // (K + K * (K + 1) // 2)), 64
                        step = D["sqp"] if gl else D["map"]
                        scans = 0

                        def count(d):
                            nonlocal scans
                            scans += 1
                            return tiles(d)

                        with ThreadPoolExecutor(max_workers=1) as pool:
                            D["copy_pool"] = pool
                            for rot in range(3):
                                with self.subTest(K=K, gl=gl, rotation=rot):
                                    if rot:
                                        self.assertIsNot(p2, D["p2"])
                                    step(D, p, q, p1, q1, True)
                                    step(D, p1, q1, p2, q2, True)
                                    ref = [x.get().view(np.uint64) for x in (p1, p2, q1, q2)]
                                    if rot == 0:
                                        L = D["likelihood"](D, p, q)
                                        self.assertEqual(gpu._streamedScoreQ(D, p, q), L)
                                    elif K <= 3 and rot == 1:
                                        gpu._streamedScoreQ(D, p1, q1)
                                    p2.fill(cp.nan)
                                    gc.collect()
                                    size = cp.get_default_memory_pool().used_bytes()
                                    scans = 0
                                    with patch.object(gpu, "_backendTiles", new=count):
                                        self.assertTrue(gpu._streamedPair(D, p, q, p1, p2, q1, q2))
                                    self.assertEqual(scans, 2 if rot == 0 else 3)
                                    self.assertEqual(
                                        cp.get_default_memory_pool().used_bytes(), size
                                    )
                                    for a, b in zip((p1, p2, q1, q2), ref, strict=True):
                                        np.testing.assert_array_equal(a.get().view(np.uint64), b)
                                    assertValid(p2.get(), q2.get())
                                    if K != 2:
                                        np.testing.assert_array_equal(
                                            q2.get()[-ny:], D["y_val"].get()
                                        )
                                    p, p1, p2 = p2, p, p1
                                    q, q1, q2 = q2, q, q1
                        if K <= 3:
                            D["p_map32"] = None
                            with patch.object(
                                gpu, "_streamedQMap", side_effect=AssertionError("Exact map")
                            ):
                                self.assertFalse(gpu._streamedPair(D, p, q, p1, p2, q1, q2))
                        np.testing.assert_array_equal(raw, data)
                        a = x = None
                        del D, p, q, p1, p2, q1, q2, X, src, raw, step, a, x
                        gpu._releaseCuda(cp)

    def test_high_k_pair_reuses_full_statistics_and_preserves_maps(self):
        with cudaSession() as cp:
            for K, r in ((32, 7), (56, 5)):
                for gl in (False, True):
                    for fold in (False, True):
                        G, P, Q, _ = makeEmFixture("likelihood" if gl else "packed", 257, 73, K)
                        X = kernels.foldView(G, 1, 3, 493) if fold else G
                        y = Q[-7:].copy() if fold else None
                        build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                        with patch.object(gpu, "_tiledRows", return_value=r):
                            D = build(
                                cp,
                                np,
                                X,
                                P,
                                Q,
                                max_bytes=19 * G["data"][0].nbytes,
                                prefetch=False,
                                exact=True,
                                mixed=True,
                            )
                        gpu._prepareOptimizer(D, y, False)
                        gpu._superQ(D, D["Q"])
                        self.assertNotIn("H_q", D)
                        self.assertEqual(D["tiled"]["qn"], len(Q))
                        p, q, p1, p2, q1, q2 = (D[k] for k in ("P", "Q", "p1", "p2", "q1", "q2"))
                        step = D["sqp"] if gl else D["map"]
                        for rot in range(2):
                            with self.subTest(K=K, gl=gl, fold=fold, rotation=rot):
                                with patch.object(
                                    gpu, "_backendTiles", wraps=gpu._backendTiles
                                ) as tiles:
                                    step(D, p, q, p1, q1, True)
                                    step(D, p1, q1, p2, q2, True)
                                self.assertEqual(tiles.call_count, 4)
                                ref = [x.get().view(np.uint64) for x in (p1, p2, q1, q2)]
                                p2.fill(cp.nan)
                                gc.collect()
                                size = cp.get_default_memory_pool().used_bytes()
                                with patch.object(
                                    gpu, "_backendTiles", wraps=gpu._backendTiles
                                ) as tiles:
                                    self.assertTrue(gpu._streamedPair(D, p, q, p1, p2, q1, q2))
                                self.assertEqual(tiles.call_count, 3)
                                self.assertEqual(cp.get_default_memory_pool().used_bytes(), size)
                                for x, expected in zip((p1, p2, q1, q2), ref, strict=True):
                                    np.testing.assert_array_equal(x.get().view(np.uint64), expected)
                                assertValid(p2.get(), q2.get())
                                p, p1, p2 = p2, p, p1
                                q, q1, q2 = q2, q, q1
                        x = None
                        del D, p, q, p1, p2, q1, q2, step, x
                        gpu._releaseCuda(cp)

    def test_full_q_span_preserves_mixed_exact_and_projection_maps(self):
        with cudaSession() as cp:
            for gl in (False, True):
                for fixed in (False, True):
                    G, P, Q, _ = makeEmFixture("likelihood" if gl else "packed", 73, 53, 32)
                    G["mapped"] = True
                    G["data"].flags.writeable = False
                    G = kernels.foldView(G, 1, 3, 429)
                    before = G["data"].tobytes()
                    ref = {}
                    for full in (False, True):
                        with (
                            patch.object(gpu, "_tiledRows", return_value=17),
                            patch.object(defaults, "GPU_SQP_STAT_BYTES", 34 * 8 * (32 + 528)),
                            patch.object(
                                defaults, "GPU_SQP_FULL_STAT_BYTES", (1 << 30) if full else 0
                            ),
                        ):
                            build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                            D = build(
                                cp,
                                np,
                                G,
                                P,
                                Q,
                                max_bytes=11 * G["data"][0].nbytes,
                                prefetch=True,
                                exact=True,
                                mixed=True,
                                fixed=fixed,
                            )
                        self.assertEqual(D["tiled"]["qn"], 53 if full else 34)
                        po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                        fn = (
                            D["sqp_q" if fixed else "sqp"] if gl else D["map_q" if fixed else "map"]
                        )
                        for mixed in (True, False):
                            with patch.object(
                                gpu, "_backendTiles", wraps=gpu._backendTiles
                            ) as tiles:
                                if fixed:
                                    fn(D, D["P"], D["Q"], qo, mixed)
                                    cp.copyto(po, D["P"])
                                else:
                                    fn(D, D["P"], D["Q"], po, qo, mixed)
                            p, q = cp.asnumpy(po), cp.asnumpy(qo)
                            with self.subTest(gl=gl, fixed=fixed, full=full, mixed=mixed):
                                self.assertEqual(
                                    tiles.call_count, (1 if full else 2) + int(not fixed)
                                )
                                if full:
                                    np.testing.assert_array_equal(p, ref[mixed][0])
                                    np.testing.assert_array_equal(q, ref[mixed][1])
                                else:
                                    ref[mixed] = p, q
                                assertValid(p, q)
                                self.assertEqual(G["data"].tobytes(), before)
                        del D, po, qo
                        gpu._releaseCuda(cp)

    def test_q_cast_reuse_preserves_shards_and_rotating_states(self):
        with cudaSession() as cp:
            for gl in (False, True):
                for mode in ("resident", "streamed"):
                    G, P, Q, _ = makeEmFixture("likelihood" if gl else "packed", 139, 53, 32)
                    X = kernels.foldView(G, 1, 3, 493)
                    kw = (
                        {}
                        if mode == "resident"
                        else {"max_bytes": 11 * G["data"][0].nbytes, "exact": True}
                    )
                    with patch.object(gpu, "_tiledRows", return_value=17):
                        D = gpu._tiledBackend(cp, np, X, P, Q, gl=gl, mixed=True, **kw)
                    gpu._prepareSupervision(D, Q[-7:].copy())
                    W = D["tiled"]
                    W["qn"] = 17
                    prod = W.pop("prod")
                    q, out = D["Q"], cp.empty_like(D["Q"])
                    for rot in range(3):
                        with self.subTest(gl=gl, mode=mode, rotation=rot):
                            gpu._tiledQMap(D, D["P"], q, out, True)
                            ref = [x.get() for x in (out, W["g"], W["h"])]
                            W["prod"] = prod
                            prod.fill(cp.nan)
                            W["q32"].fill(cp.nan)
                            gpu._tiledQMap(D, D["P"], q, out, True)
                            for x, y in zip((out, W["g"], W["h"]), ref, strict=True):
                                np.testing.assert_array_equal(x.get(), y)
                            q, out = out, q
                            W.pop("prod")
                    del D, W, prod, q, out
                    gpu._releaseCuda(cp)

    def test_fixed_q_products_preserve_rotating_maps_and_curvature(self):
        with cudaSession() as cp:
            for K in (5, 17, 32, 128):
                for N in (13, 53):
                    for gl in (False, True):
                        G, P, Q, _ = makeEmFixture("likelihood" if gl else "packed", 139, N, K)
                        G["mapped"] = True
                        G["data"].flags.writeable = False
                        X = kernels.foldView(G, 1, 3, 491)
                        build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                        with patch.object(gpu, "_tiledRows", return_value=17):
                            D = build(
                                cp,
                                np,
                                X,
                                P,
                                Q,
                                max_bytes=11 * G["data"][0].nbytes,
                                prefetch=True,
                                exact=True,
                                mixed=True,
                            )
                        gpu._prepareOptimizer(D, Q[-7:].copy(), False)
                        gpu._superQ(D, D["Q"])
                        W = D["tiled"]
                        prod = W.pop("prod")
                        p, q, p1, p2, q1, q2 = (D[k] for k in ("P", "Q", "p1", "p2", "q1", "q2"))
                        step = D["sqp" if gl else "map"]
                        for rot in range(3):
                            with self.subTest(K=K, N=N, gl=gl, rotation=rot):
                                step(D, p, q, p1, q1, True)
                                step(D, p1, q1, p2, q2, True)
                                ref = [a.get() for a in (p1, p2, q1, q2)]
                                W["prod"] = prod
                                prod.fill(cp.nan)
                                if not gpu._streamedPair(D, p, q, p1, p2, q1, q2):
                                    step(D, p, q, p1, q1, True)
                                    step(D, p1, q1, p2, q2, True)
                                for a, b in zip((p1, p2, q1, q2), ref, strict=True):
                                    np.testing.assert_array_equal(a.get(), b)
                                assertValid(p2.get(), q2.get())
                                p, p1, p2 = p2, p, p1
                                q, q1, q2 = q2, q, q1
                                W.pop("prod")
                        W["prod"] = prod
                        gpu._releaseMixed(D)
                        self.assertNotIn("prod", D.get("tiled", {}))
                        del D, W, prod, p, q, p1, p2, q1, q2, step
                        gpu._releaseCuda(cp)

    def test_mixed_statistics_match_float64_algebra_for_both_inputs(self):
        with cudaSession() as cp:
            for gl in (False, True):
                for K in (1, 2, 3, 4, 8, 9, 16, 17, 32, 64, 128):
                    M, N = (139, 137) if K >= 64 else (73, 53)
                    G, P, Q, _ = makeEmFixture("likelihood" if gl else "packed", M, N, K)
                    if gl:
                        L = G["data"]
                        L[0], L[1], L[2], L[3] = [0, 0, 1], [1, 0, 0], [0.49, 0.02, 0.49], 1 / 3
                        L[4, 0] = [-0.0, 0.0, 1.0]
                        P[0], P[1], P[2] = 1e-5, 1 - 1e-5, 0.5
                        h = np.clip(P @ Q.T, 1e-5, 1 - 1e-5)
                        l0, l1, l2 = L.astype(float).transpose(2, 0, 1)
                        a = l0 - 2 * l1 + l2
                        den = l0 * (1 - h) ** 2 + 2 * l1 * h * (1 - h) + l2 * h * h
                        s = (2 * (l1 - l0) + 2 * a * h) / den
                        w = s * s - 2 * a / den
                        skip = np.signbit(l0) | ((l0 == l1) & (l1 == l2))
                        s[skip], w[skip] = 0, 0
                        self.assertTrue(np.any(w < 0))
                        i, j = np.triu_indices(K)
                        g, H = s.T @ P, w.T @ (P[:, i] * P[:, j])
                    else:
                        G["data"].flags.writeable = False
                        g, H = referenceSqpStats(_unpack(G), P, Q, True)
                    cap = 34 * 8 * (K + K * (K + 1) // 2)
                    build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                    with (
                        self.subTest(gl=gl, K=K),
                        patch.object(gpu, "_tiledRows", return_value=17),
                        patch.object(defaults, "GPU_SQP_STAT_BYTES", cap),
                        patch.object(defaults, "GPU_SQP_FULL_STAT_BYTES", 0),
                    ):
                        D = build(
                            cp,
                            np,
                            G,
                            P,
                            Q,
                            max_bytes=11 * G["data"][0].nbytes,
                            prefetch=False,
                            exact=True,
                            mixed=True,
                        )
                    out = cp.empty_like(D["Q"])
                    D["sqp_q" if gl else "map_q"](D, D["P"], D["Q"], out, True)
                    W = D.get("tiled")
                    dg, dh = (W["g"], W["h"]) if W else (D["g_q"], D["H_q"])
                    n = N if K <= 16 else N % W["qn"] or W["qn"]
                    np.testing.assert_allclose(dg[:n].get(), g[-n:], atol=2e-4, rtol=5e-5)
                    np.testing.assert_allclose(dh[:n].get(), H[-n:], atol=2e-4, rtol=5e-5)
                    self.assertEqual((dg.dtype, dh.dtype), (cp.float64, cp.float64))
                    assertValid(P, out.get())
                    del D, W, dg, dh, out
                    gpu._releaseCuda(cp)

    def test_shared_statistics_cover_marker_tiles_larger_than_samples(self):
        with cudaSession() as cp:
            for K, gl in ((K, gl) for K in (4, 16) for gl in (False, True)):
                G, P, Q, _ = makeEmFixture("likelihood" if gl else "packed", 139, 53, K)
                build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                D = build(
                    cp,
                    np,
                    G,
                    P,
                    Q,
                    max_bytes=G["data"].nbytes,
                    prefetch=False,
                    exact=True,
                    mixed=True,
                )
                W = D["tiled"]
                self.assertTrue(W["g"] is D["g_q"] and W["h"] is D["H_q"])
                self.assertGreater(W["m"], Q.shape[0])
                self.assertGreaterEqual(W["g"].shape[0], W["m"])
                po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                for mixed in (True, False):
                    D["sqp" if gl else "map"](D, D["P"], D["Q"], po, qo, mixed)
                    assertValid(cp.asnumpy(po), cp.asnumpy(qo))
                del D, W, po, qo
                gpu._releaseCuda(cp)

    def test_mixed_and_exact_maps_preserve_modes_with_async_tails(self):
        with cudaSession() as cp:
            for K, gl in ((K, gl) for K in (2, 5, 17, 128) for gl in (False, True)):
                M, N = (139, 137) if K == 128 else (73, 53)
                for fixed in (False, True):
                    G, P, Q, _ = makeEmFixture("likelihood" if gl else "packed", M, N, K)
                    G["mapped"] = True
                    G["data"].flags.writeable = False
                    before = G["data"].tobytes()
                    X = kernels.foldView(G, 1, 3, 429)
                    y = None if fixed else np.zeros(N, dtype=np.uint8)
                    if y is not None:
                        y[:2] = [1, min(K, 2)]
                        expected = np.full((2, K), 1e-5)
                        expected[np.arange(2), y[:2] - 1] = 1.0 - 1e-5
                        expected /= np.cumsum(expected, axis=1)[:, -1:]
                    with (
                        self.subTest(K=K, gl=gl, fixed=fixed),
                        patch.object(gpu, "_tiledRows", return_value=17),
                        patch.object(
                            defaults, "GPU_SQP_STAT_BYTES", 34 * 8 * (K + K * (K + 1) // 2)
                        ),
                        patch.object(defaults, "GPU_SQP_FULL_STAT_BYTES", 0),
                    ):
                        build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                        D = build(
                            cp,
                            np,
                            X,
                            P,
                            Q,
                            max_bytes=11 * G["data"][0].nbytes,
                            prefetch=True,
                            exact=True,
                            mixed=True,
                            fixed=fixed,
                        )
                    D.pop("G_cache", None)
                    D["cache_rows"] = 0
                    if not gl and gpu._useBlas(K):
                        W = D["tiled"]
                        self.assertFalse(any(key in W for key in ("s", "w", "z", "t")))
                        self.assertEqual(W["tab"].dtype, cp.float64)
                        self.assertTrue(W["g"] is D["g_q"] and W["h"] is D["H_q"])
                        del W
                    gpu._prepareSupervision(D, y)
                    p0 = D["P"].copy()
                    po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    fn = D["sqp_q" if fixed else "sqp"] if gl else D["map_q" if fixed else "map"]
                    for mixed in (True, False):
                        if fixed:
                            fn(D, D["P"], D["Q"], qo, mixed)
                            cp.copyto(po, D["P"])
                        else:
                            fn(D, D["P"], D["Q"], po, qo, mixed)
                        p, q = cp.asnumpy(po), cp.asnumpy(qo)
                        assertValid(p, q)
                        if y is not None:
                            np.testing.assert_allclose(q[:2], expected, atol=5e-15, rtol=0)
                        self.assertTrue(np.isfinite(D["likelihood"](D, po, qo)))
                        np.testing.assert_array_equal(cp.asnumpy(D["P"]), cp.asnumpy(p0))
                    self.assertEqual(G["data"].tobytes(), before)
                    self.assertTrue(D["async_tiles"])
                    del D, po, qo, p0
                    gpu._releaseCuda(cp)

    def test_mapped_streams_restore_advice_after_scans_and_early_close(self):
        with cudaSession() as cp:
            seq = getattr(mmap, "MADV_SEQUENTIAL", None)
            normal = getattr(mmap, "MADV_NORMAL", None)
            if seq is None or normal is None:
                self.skipTest("Sequential mapping advice is unavailable")
            for gl in (False, True):
                for sliced in (False, True):
                    G, P, Q = makeLargeFixture(17, gl, 43, 37)
                    with tempfile.TemporaryDirectory() as dr:
                        src = readonlyMemmap(G["data"], dr, "panel.npy")
                        if not hasattr(src._mmap, "madvise"):
                            self.skipTest("Mapping advice is unavailable")
                        idx = slice(1, -1) if sliced else slice(None)
                        G["data"], G["mapped"] = np.asarray(src)[idx], True
                        P = P[idx].copy()
                        data = G["data"].copy()
                        self.assertFalse(
                            isinstance(G["data"], np.memmap) or G["data"].flags.writeable
                        )
                        pr, qr = np.empty_like(P), np.empty_like(Q)
                        functions.sqpMap(G, P, Q, pr, qr, functions.sqpState(P, Q))
                        for prefetch, n in ((False, 2), (True, 2), (False, 16), (True, 16)):
                            events, mm = [], src._mmap

                            def advise(value):
                                events.append(value)
                                mm.madvise(value)

                            class Pool(ThreadPoolExecutor):
                                def __exit__(self, *args):
                                    result = super().__exit__(*args)
                                    events.append("closed")
                                    return result

                            D = gpu._tiledBackend(
                                cp,
                                np,
                                G,
                                P,
                                Q,
                                gl=gl,
                                max_bytes=7 * data[0].nbytes,
                                exact=True,
                                prefetch=prefetch,
                            )
                            if prefetch:
                                self.assertTrue(D.get("async_tiles", False))
                                D["cache_rows"] = 0
                            expected = [seq] + (["closed"] if prefetch else []) + [normal]
                            advice = Mock(side_effect=advise)
                            with (
                                self.subTest(gl=gl, sliced=sliced, prefetch=prefetch, threads=n),
                                patch.object(src, "_mmap", SimpleNamespace(madvise=advice)),
                                patch.object(gpu, "ThreadPoolExecutor", Pool),
                                patch.dict(gpu.os.environ, OMP_NUM_THREADS=str(n)),
                            ):
                                rows = [B.get() for _, _, _, B in gpu._backendTiles(D)]
                                np.testing.assert_array_equal(np.concatenate(rows), data)
                                self.assertEqual(events, expected)
                                events.clear()
                                tiles = gpu._backendTiles(D)
                                _, _, _, B = next(tiles)
                                np.testing.assert_array_equal(B.get(), data[:7])
                                self.assertEqual(events, [seq])
                                tiles.close()
                                self.assertEqual(events, expected)
                                events.clear()
                                p, q = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                                D["sqp" if gl else "map"](D, D["P"], D["Q"], p, q)
                                np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                                np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                                L = D["likelihood"](D, p, q)
                                self.assertEqual(events, expected * 3)
                                ref = kernels.loglikeMissing(G, p.get(), q.get())
                                np.testing.assert_allclose(L, ref, atol=1e-8, rtol=1e-12)
                                np.testing.assert_array_equal(G["data"], data)
                                G["data"] = np.array(data, copy=True)
                                G["data"].flags.writeable = False
                                D["G_host"] = G["data"]
                                advice.reset_mock()
                                rows = [B.get() for _, _, _, B in gpu._backendTiles(D)]
                                np.testing.assert_array_equal(np.concatenate(rows), data)
                                advice.assert_not_called()
                                G["data"] = np.asarray(src)[idx]
                            del D, p, q

    def test_larger_streamed_exact_tiles_preserve_tails_folds_and_supervision(self):
        with cudaSession() as cp:
            for K in (64, 100):
                G, P, Q = makeLargeFixture(K, M=1027, N=1031)
                G = kernels.foldView(G, 1, 3, 1881)
                data = G["data"].copy()
                y = np.zeros(Q.shape[0], dtype=np.uint8)
                y[::17] = K
                kernels.superQ(Q, y)
                for fixed in (False, True):
                    pr, qr = None if fixed else np.empty_like(P), np.empty_like(Q)
                    functions.sqpMap(G, P, Q, pr, qr, functions.sqpState(P, Q, fixed=fixed), y)
                    D = gpu._tiledBackend(
                        cp,
                        np,
                        G,
                        P,
                        Q,
                        fixed=fixed,
                        max_bytes=1025 * G["data"][0].nbytes,
                        exact=True,
                        prefetch=False,
                        mixed=False,
                        supervision=gpu._supervisionBytes(np, y),
                    )
                    gpu._prepareSupervision(D, y)
                    W = D["tiled"]
                    m, n = W["m"], W["n"]
                    self.assertEqual((n, W["qn"]), ({64: 1031, 100: 515}[K], D["N"]))
                    self.assertFalse(any(key.endswith("32") for key in W))
                    r = gpu._tiledRows(D["M"], D["N"], K, True, defaults.GPU_SQP_WORKSPACE_BYTES)
                    self.assertLess(r, n)
                    W["m"], W["n"] = min(r, D["chunk"]), r
                    p, q = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    fn = D["map_q" if fixed else "map"]
                    if fixed:
                        fn(D, D["P"], D["Q"], q)
                    else:
                        fn(D, D["P"], D["Q"], p, q)
                    pp, qq = None if fixed else p.get(), q.get()
                    W["m"], W["n"] = m, n
                    stream = cp.cuda.Stream(non_blocking=True)
                    blas = cp.cuda.cublas
                    handle = cp.cuda.device.get_cublas_handle()
                    math = blas.getMathMode(handle)
                    try:
                        blas.setMathMode(handle, blas.CUBLAS_TENSOR_OP_MATH)
                        with stream:
                            W["g"].fill(cp.nan)
                            W["h"].fill(cp.nan)
                            q.fill(cp.nan)
                            if fixed:
                                fn(D, D["P"], D["Q"], q)
                            else:
                                p.fill(cp.nan)
                                fn(D, D["P"], D["Q"], p, q)
                        stream.synchronize()
                        with self.subTest(K=K, fixed=fixed):
                            self.assertEqual(blas.getMathMode(handle), blas.CUBLAS_TENSOR_OP_MATH)
                            np.testing.assert_allclose(q.get(), qq, atol=5e-10, rtol=5e-9)
                            np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                            np.testing.assert_allclose(q.get()[y > 0], Q[y > 0], atol=2e-16, rtol=0)
                            np.testing.assert_array_equal(D["P"].get(), P)
                            np.testing.assert_array_equal(D["Q"].get(), Q)
                            np.testing.assert_array_equal(G["data"], data)
                            if not fixed:
                                np.testing.assert_allclose(p.get(), pp, atol=5e-10, rtol=5e-9)
                                np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                            assertValid(P if fixed else p.get(), q.get())
                            L = D["likelihood"](D, D["P"] if fixed else p, q)
                            ref = kernels.loglikeMissing(G, P if fixed else p.get(), q.get())
                            np.testing.assert_allclose(L, ref, atol=1e-8, rtol=1e-12)
                    finally:
                        blas.setMathMode(handle, math)
                    del D, W, p, q

    def test_streamed_q_spans_preserve_maps_with_tails_folds_and_supervision(self):
        with cudaSession() as cp:
            for gl in (False, True):
                G, P, Q = makeLargeFixture(128, gl, 263, 527)
                if gl:
                    G["data"][:7, :11] = np.array([1, 0.05, 1], dtype=np.float32) / 2.05
                G = kernels.foldView(G, 1, 3, 1881)
                G["mapped"] = True
                data = G["data"].copy()
                y = np.zeros(Q.shape[0], dtype=np.uint8)
                y[1::17] = 128
                kernels.superQ(Q, y)
                for fixed in (False, True):
                    pr, qr = None if fixed else np.empty_like(P), np.empty_like(Q)
                    functions.sqpMap(G, P, Q, pr, qr, functions.sqpState(P, Q, fixed=fixed), y)
                    for prefetch in (False, True):
                        D = gpu._tiledBackend(
                            cp,
                            np,
                            G,
                            P,
                            Q,
                            gl=gl,
                            fixed=fixed,
                            max_bytes=19 * G["data"][0].nbytes,
                            exact=True,
                            prefetch=prefetch,
                        )
                        gpu._prepareSupervision(D, y)
                        W = D["tiled"]
                        if prefetch:
                            self.assertTrue(D.get("async_tiles", False))
                            D["cache_rows"] = min(2 * D["chunk"] + 1, D["M"])
                        p, q = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                        fn = (
                            D["sqp_q" if fixed else "sqp"] if gl else D["map_q" if fixed else "map"]
                        )
                        W["qn"] = W["n"]
                        if fixed:
                            fn(D, D["P"], D["Q"], q)
                        else:
                            fn(D, D["P"], D["Q"], p, q)
                        pp, qq = None if fixed else p.get(), q.get()
                        W["qn"] = 2 * W["n"]
                        self.assertLess(W["qn"], D["N"])
                        mt = (D["M"] + W["m"] - 1) // W["m"]
                        nt = (D["N"] + W["n"] - 1) // W["n"]
                        stream = cp.cuda.Stream(non_blocking=True)
                        blas = cp.cuda.cublas
                        handle = cp.cuda.device.get_cublas_handle()
                        math = blas.getMathMode(handle)
                        try:
                            blas.setMathMode(handle, blas.CUBLAS_TENSOR_OP_MATH)
                            for _ in range(2):
                                if prefetch:
                                    D["cache_ready"] = False
                                outer = Mock(wraps=W["outer"])
                                with (
                                    patch.object(
                                        gpu, "_backendTiles", wraps=gpu._backendTiles
                                    ) as tiles,
                                    patch.dict(W, {"outer": outer}),
                                ):
                                    with stream:
                                        W["g"].fill(cp.nan)
                                        W["h"].fill(cp.nan)
                                        q.fill(cp.nan)
                                        if fixed:
                                            fn(D, D["P"], D["Q"], q)
                                        else:
                                            p.fill(cp.nan)
                                            fn(D, D["P"], D["Q"], p, q)
                                    stream.synchronize()
                                with self.subTest(gl=gl, fixed=fixed, prefetch=prefetch):
                                    self.assertEqual(tiles.call_count, 2 + int(not fixed))
                                    self.assertEqual(
                                        outer.call_count, mt * (2 + (0 if fixed else nt))
                                    )
                                    self.assertEqual(
                                        blas.getMathMode(handle), blas.CUBLAS_TENSOR_OP_MATH
                                    )
                                    np.testing.assert_array_equal(q.get(), qq)
                                    np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                                    np.testing.assert_allclose(
                                        q.get()[y > 0], Q[y > 0], atol=2e-16, rtol=0
                                    )
                                    np.testing.assert_array_equal(D["P"].get(), P)
                                    np.testing.assert_array_equal(D["Q"].get(), Q)
                                    np.testing.assert_array_equal(G["data"], data)
                                    if not fixed:
                                        np.testing.assert_array_equal(p.get(), pp)
                                        np.testing.assert_allclose(
                                            p.get(), pr, atol=5e-10, rtol=5e-9
                                        )
                                    assertValid(P if fixed else p.get(), q.get())
                        finally:
                            blas.setMathMode(handle, math)
                        del D, W, p, q

    def test_streamed_maps_preserve_folds_supervision_and_projection(self):
        with cudaSession() as cp:
            for gl in (False, True):
                G, P, Q = makeLargeFixture(128, gl)
                G = kernels.foldView(G, 1, 3, 1881)
                for fixed in (False, True):
                    y = np.zeros(Q.shape[0], dtype=np.uint8)
                    y[::17] = 128
                    kernels.superQ(Q, y)
                    pr, qr = None if fixed else np.empty_like(P), np.empty_like(Q)
                    functions.sqpMap(G, P, Q, pr, qr, functions.sqpState(P, Q, fixed=fixed), y)
                    for stream in (False, True):
                        args = (
                            {"max_bytes": 19 * G["data"][0].nbytes, "exact": True} if stream else {}
                        )
                        D = gpu._tiledBackend(cp, np, G, P, Q, gl=gl, fixed=fixed, **args)
                        gpu._prepareSupervision(D, y)
                        p, q = None if fixed else cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                        fn = (
                            D["sqp_q" if fixed else "sqp"] if gl else D["map_q" if fixed else "map"]
                        )
                        if fixed:
                            fn(D, D["P"], D["Q"], q)
                        else:
                            fn(D, D["P"], D["Q"], p, q)
                        with self.subTest(gl=gl, fixed=fixed, stream=stream):
                            np.testing.assert_allclose(q.get(), qr, atol=5e-10, rtol=5e-9)
                            np.testing.assert_allclose(q.get()[y > 0], Q[y > 0], atol=2e-16, rtol=0)
                            np.testing.assert_array_equal(D["P"].get(), P)
                            if not fixed:
                                np.testing.assert_allclose(p.get(), pr, atol=5e-10, rtol=5e-9)
                            L = D["likelihood"](D, D["P"], D["Q"])
                            self.assertAlmostEqual(L, kernels.loglikeMissing(G, P, Q), places=8)
                            dev, count = gpu._foldDeviance(D, D["P"], D["Q"])
                            ref = kernels.devianceFold(
                                G, P, Q, G["fold"], G["folds"], G["fold_seed"]
                            )
                            self.assertAlmostEqual(dev, ref[0], places=8)
                            self.assertEqual(count, ref[1])
                        del D, p, q

    def test_likelihood_streamed_sqp_maps_match_cpu_when_available(self):
        with cudaSession() as cp:
            for K in (3, 4, 8, 9, 16):
                _, G, P, Q = makeLikelihoodFixture(M=83, N=37, K=K)
                G["data"][2] = np.float32(1.0 / 3.0)
                G["data"][:, 3] = np.float32(1.0 / 3.0)
                for fold in (False, True):
                    X = kernels.foldView(G, 1, 4, 81) if fold else G
                    p_ref, q_ref = np.empty_like(P), np.empty_like(Q)
                    functions.sqpMap(X, P, Q, p_ref, q_ref, functions.sqpState(P, Q))
                    for fixed in (False, True):
                        with self.subTest(K=K, fold=fold, fixed=fixed):
                            D = gpu._likelihoodStreamedBackend(
                                cp,
                                np,
                                X,
                                P,
                                Q,
                                max_bytes=13 * 37 * 12,
                                prefetch=False,
                                exact=True,
                                fixed=fixed,
                            )
                            p_out, q_out = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                            for _ in range(2):
                                if fixed:
                                    D["sqp_q"](D, D["P"], D["Q"], q_out)
                                else:
                                    D["sqp"](D, D["P"], D["Q"], p_out, q_out)
                                    np.testing.assert_allclose(
                                        cp.asnumpy(p_out), p_ref, atol=2e-10, rtol=2e-10
                                    )
                                np.testing.assert_allclose(
                                    cp.asnumpy(q_out), q_ref, atol=2e-10, rtol=2e-10
                                )
                                L = D["likelihood"](D, D["P"], D["Q"])
                                np.testing.assert_allclose(
                                    L, kernels.loglike(X, P, Q), atol=1e-8, rtol=1e-12
                                )
                                D["map_q"](D, D["P"], D["Q"], q_out)
                            del D, p_out, q_out
                            gpu._releaseCuda(cp)

    def test_cuda_triplets_resident_and_streamed_match_original_when_available(self):
        with cudaSession() as cp:
            M, N = 43, 137
            ks = (1, 2, 3, 4, 5, 8, 9, 16, 17, 18, 31, 32, 33, 64, 128)
            for K, folded, mode in product(ks, (False, True), ("resident", "streamed")):
                with self.subTest(K=K, folded=folded, mode=mode):
                    _, G, P, Q = makeLikelihoodFixture(M=M, N=N, K=K)
                    P[0], P[4] = 1e-5, 1.0 - 1e-5
                    P[5] = np.where(np.arange(K) % 2, 1e-5, 1.0 - 1e-5)
                    Q[:K] = 1e-5
                    Q[np.arange(K), np.arange(K)] = 1.0 - (K - 1) * 1e-5
                    Q /= Q.sum(axis=1, keepdims=True)
                    flat = np.float32(1 / 3)
                    G["data"][0, :4] = [[0.6, 0.4, 1e-20], [0, 0, 1], [1, 0, 0], [flat] * 3]
                    G["data"][1:4], G["data"][:, 4] = flat, flat
                    G["data"][:, 5] = flat
                    G["data"][4, 5, 1] = np.nextafter(flat, np.float32(1))
                    X = kernels.foldView(G, 1, 3, 8443) if folded else G
                    nrm = np.full(N, 2.0 * M)
                    L_ref = kernels.loglike(X, P, Q)
                    raw = G["data"].copy()
                    if folded:
                        raw[foldMask(raw.shape[:2], 1, 3, 8443)] = flat
                    n_ref = np.count_nonzero(np.ptp(raw, axis=2))
                    self.assertEqual(kernels.stoppingCount(X, nrm), n_ref)
                    p_ref, q_ref = referenceEmMap(raw, P, Q)
                    D = (
                        gpu._likelihoodResidentBackend(cp, np, X, P, Q)
                        if mode == "resident"
                        else gpu._likelihoodStreamedBackend(
                            cp, np, X, P, Q, max_bytes=7 * G["data"][0].nbytes, prefetch=False
                        )
                    )
                    po, qo = cp.empty_like(D["P"]), cp.empty_like(D["Q"])
                    D["map"](D, D["P"], D["Q"], po, qo)
                    np.testing.assert_allclose(cp.asnumpy(po), p_ref, atol=2e-11, rtol=2e-11)
                    np.testing.assert_allclose(cp.asnumpy(qo), q_ref, atol=2e-11, rtol=2e-11)
                    np.testing.assert_array_equal(cp.asnumpy(po)[1:4], P[1:4])
                    np.testing.assert_array_equal(cp.asnumpy(qo)[4], Q[4])
                    D["map_q"](D, D["P"], D["Q"], qo)
                    np.testing.assert_allclose(cp.asnumpy(qo), q_ref, atol=2e-11, rtol=2e-11)
                    self.assertAlmostEqual(D["likelihood"](D, D["P"], D["Q"]), L_ref, places=9)
                    np.testing.assert_array_equal(
                        cp.asnumpy(gpu._foldCounts(D)), 2.0 * (np.ptp(raw, axis=2) != 0).sum(0)
                    )
                    if folded:
                        with self.assertRaisesRegex(ValueError, "without informative"):
                            gpu._fitStart(D, nrm, {}, None)
                        dev, n = kernels.devianceFold(G, P, Q, 1, 3, 8443)
                        dev_obs, actual_n = gpu._foldDeviance(D, D["P"], D["Q"])
                        self.assertAlmostEqual(dev_obs, dev, places=9)
                        self.assertEqual(actual_n, n)
                    else:
                        n, L = gpu._fitStart(D, nrm, {}, None)
                        self.assertEqual(n, n_ref)
                        self.assertAlmostEqual(L, L_ref, places=9)
                    del D, po, qo
                    gpu._releaseCuda(cp)

    def test_likelihood_cuda_zal_refinement_when_available(self):
        with cudaSession() as cp:
            _, G, P, Q = makeLikelihoodFixture(M=83, N=37, K=3)
            y = np.zeros(Q.shape[0], dtype=np.uint8)
            y[:3] = (1, 2, 3)
            kernels.superQ(Q, y)
            for stream in (False, True):
                for fold in (False, True):
                    for fixed in (False, True):
                        with self.subTest(stream=stream, fold=fold, fixed=fixed):
                            X = kernels.foldView(G, 1, 4, 81) if fold else G
                            if stream:
                                D = gpu._likelihoodStreamedBackend(
                                    cp,
                                    np,
                                    X,
                                    P,
                                    Q,
                                    max_bytes=13 * 37 * 12,
                                    prefetch=False,
                                    exact=True,
                                    fixed=fixed,
                                )
                            else:
                                D = gpu._likelihoodResidentBackend(cp, np, X, P, Q, fixed=fixed)
                            gpu._prepareOptimizer(D, y, fixed)
                            p, q = D["P"], D["Q"]
                            p1, p2, q1, q2 = (D[x] for x in ("p1", "p2", "q1", "q2"))
                            L = D["likelihood"](D, p, q)
                            for _ in range(5):
                                val, first = gpu._sqpProposal(
                                    cp, D, p, q, p1, p2, q1, q2, D["Z"], L, False, fixed
                                )
                                self.assertGreater(val, L)
                                if first:
                                    if not fixed:
                                        p, p1 = p1, p
                                    q, q1 = q1, q
                                else:
                                    if not fixed:
                                        p, p2 = p2, p
                                    q, q2 = q2, q
                                L = val
                                ph, qh = cp.asnumpy(p), cp.asnumpy(q)
                                np.testing.assert_allclose(qh.sum(axis=1), 1.0, atol=2e-13, rtol=0)
                                np.testing.assert_array_equal(qh[:3], Q[:3])
                                self.assertTrue(np.all((ph >= 1e-5) & (ph <= 1 - 1e-5)))
                                self.assertTrue(np.all(qh > 0))
                                self.assertAlmostEqual(L, kernels.loglike(X, ph, qh), delta=2e-8)
                                if fixed:
                                    np.testing.assert_array_equal(ph, P)
                            self.assertEqual(D["Z"]["up"].size, 0 if fixed else 3 * P.size)
                            del D, p, q, p1, p2, q1, q2
                            gpu._releaseCuda(cp)


### Check CUDA CV fold kernels, shared scores, and scoped prefix/panel reuse
class StreamedCvAndCacheCudaTest(unittest.TestCase):
    def test_shared_scores_preserve_resident_and_streamed_cv_rows(self):
        with cudaSession() as cp:
            M, N, K = 67, 1099, 17
            rng = np.random.default_rng(31951)
            x = rng.integers(0, 3, (M, N), dtype=np.uint8)
            x[2::13], x[:, 7] = 9, 9
            raw = packGenotypes(x)
            raw["mapped"] = True
            G = kernels.foldView(raw, 1, 3, 31951)
            P = rng.uniform(0.1, 0.9, (M, K))
            Q = rng.dirichlet(np.ones(K), N)
            ref = kernels.loglikeMissing(G, P, Q)
            for mode in ("resident", "streamed"):
                if mode == "resident":
                    D = gpu._residentBackend(cp, np, G, P, Q)
                else:
                    D = gpu._streamedBackend(
                        cp,
                        np,
                        G,
                        P,
                        Q,
                        max_bytes=5 * G["data"][0].nbytes,
                        exact=True,
                        prefetch=True,
                    )
                    D["cache_rows"] = D["chunk"] + 2
                with self.subTest(mode=mode):
                    L = D["likelihood"](D, D["P"], D["Q"])
                    self.assertIn("like_shared", D)
                    np.testing.assert_allclose(L, ref, atol=1e-8, rtol=1e-12)
                    if mode == "streamed":
                        self.assertTrue(D["cache_ready"])
                        dev, count = gpu._foldDeviance(D, D["P"], D["Q"])
                        dr, nr = kernels.devianceFold(raw, P, Q, 1, 3, 31951)
                        np.testing.assert_allclose(dev, dr, atol=1e-8, rtol=1e-12)
                        self.assertEqual(count, nr)
                        self.assertEqual(D["likelihood"](D, D["P"], D["Q"]), L)

    def test_cuda_cv_kernels_match_cpu_for_both_inputs(self):
        with cudaSession() as cp:
            _, _, _, G_base, P_base, Q_base = makeFixture()
            geno = G_base[:37, :19].copy()
            geno[::7, ::5] = 9
            packed = packGenotypes(geno)
            fold, folds, seed = 2, 5, 7219873
            expected, nrm_ref = maskFold(packed, fold, folds, seed)
            view = kernels.foldView(packed, fold, folds, seed)
            p, q = P_base[:37].copy(), Q_base[:19].copy()
            dev_ref = kernels.devianceFold(packed, p, q, fold, folds, seed)

            resident = gpu._residentBackend(cp, np, view, p, q)
            np.testing.assert_array_equal(
                _unpack(packedGenotypes(cp.asnumpy(resident["G"]), 19)), _unpack(expected)
            )
            np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(resident)), nrm_ref)
            dev_obs = gpu._foldDeviance(resident, resident["P"], resident["Q"])
            self.assertAlmostEqual(dev_obs[0], dev_ref[0], places=8)
            self.assertEqual(dev_obs[1], dev_ref[1])

            streamed = gpu._streamedBackend(
                cp, np, view, p, q, max_bytes=2 * packed["data"].shape[1], prefetch=False
            )
            L = streamed["likelihood"](streamed, streamed["P"], streamed["Q"])
            with patch.object(gpu, "_backendTiles", wraps=gpu._backendTiles) as tiles:
                n, score = gpu._fitStart(streamed, nrm_ref, {}, None)
            tiles.assert_called_once()
            self.assertEqual(n, nrm_ref.sum() / 2)
            np.testing.assert_allclose(score, L, rtol=1e-12, atol=1e-10)
            np.testing.assert_array_equal(streamed["train_nrm"].get(), nrm_ref)
            dev_obs = gpu._foldDeviance(streamed, streamed["P"], streamed["Q"])
            self.assertAlmostEqual(dev_obs[0], dev_ref[0], places=8)
            self.assertEqual(dev_obs[1], dev_ref[1])

            kern, _ = gpu._compileKernels(cp, 32, 128, ("mask_packed_fold",))
            streamed["fold_mask"] = kern["mask_packed_fold"]
            for b in range(0, len(geno), 11):
                B = cp.asarray(packed["data"][b : b + 11])
                gpu._maskFoldTile(streamed, b, len(B), B)
                np.testing.assert_array_equal(B.get(), expected["data"][b : b + 11])

            # Likelihood resident + streamed fold counts, deviance, and host_fold_nrm bypass
            _, G_gl, P_gl, Q_gl = makeLikelihoodFixture(M=31, N=13, K=3)
            X_gl = kernels.foldView(G_gl, 2, 5, 1881)
            nrm_gl = np.empty(G_gl["samples"])
            shared.countLikelihoodFold(G_gl["data"], nrm_gl, 2, 5, 1881)
            exp_gl = kernels.devianceFold(G_gl, P_gl, Q_gl, 2, 5, 1881)
            Dr = gpu._likelihoodResidentBackend(cp, np, X_gl, P_gl, Q_gl)
            np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(Dr)), nrm_gl)
            np.testing.assert_allclose(
                gpu._foldDeviance(Dr, Dr["P"], Dr["Q"]), exp_gl, atol=1e-10, rtol=1e-10
            )
            Ds = gpu._likelihoodStreamedBackend(
                cp, np, X_gl, P_gl, Q_gl, max_bytes=7 * G_gl["samples"] * 12, prefetch=False
            )
            L_gl = Ds["likelihood"](Ds, Ds["P"], Ds["Q"])
            with patch.object(gpu, "_backendTiles", wraps=gpu._backendTiles) as tiles:
                n_gl, s_gl = gpu._fitStart(Ds, nrm_gl, {}, None)
            tiles.assert_called_once()
            self.assertEqual(n_gl, nrm_gl.sum() / 2)
            np.testing.assert_allclose(s_gl, L_gl, rtol=1e-12, atol=1e-10)
            np.testing.assert_array_equal(Ds["train_nrm"].get(), nrm_gl)
            np.testing.assert_allclose(
                gpu._foldDeviance(Ds, Ds["P"], Ds["Q"]), exp_gl, atol=1e-10, rtol=1e-10
            )
            with patch.object(gpu, "_foldCounts", side_effect=AssertionError("Fold counted twice")):
                self.assertEqual(
                    gpu._fitStart(Ds, nrm_gl, {"host_fold_nrm": True}, L_gl),
                    (nrm_gl.sum() / 2, L_gl),
                )

            # Likelihood fold counts detect samples with zero training support
            flat = np.float32(1.0 / 3.0)
            L_sup = np.full((12, 3, 3), flat, dtype=np.float32)
            L_sup[0, 0] = L_sup[-1, 1] = L_sup[0, 2] = (0.8, 0.1, 0.1)
            G_sup = kernels.likelihoodData(L_sup)
            P_sup, Q_sup = np.tile((0.2, 0.5, 0.8), (12, 1)), np.full((3, 3), 1.0 / 3.0)
            exp_sup = np.empty(3)
            found_seed = None
            for s in range(1, 100):
                shared.countLikelihoodFold(L_sup, exp_sup, 0, 2, s)
                if exp_sup[0] == 0.0 and exp_sup[1] > 0.0 and exp_sup[2] > 0.0:
                    found_seed = s
                    break
            self.assertIsNotNone(found_seed)
            X_sup = kernels.foldView(G_sup, 0, 2, found_seed)
            np.testing.assert_array_equal(
                cp.asnumpy(
                    gpu._foldCounts(gpu._likelihoodResidentBackend(cp, np, X_sup, P_sup, Q_sup))
                ),
                exp_sup,
            )
            D_sup = gpu._likelihoodStreamedBackend(
                cp, np, X_sup, P_sup, Q_sup, max_bytes=3 * G_sup["samples"] * 12, prefetch=False
            )
            self.assertEqual(D_sup["chunk"], 3)
            np.testing.assert_array_equal(cp.asnumpy(gpu._foldCounts(D_sup)), exp_sup)

    def test_cuda_input_reuses_resident_panel_for_fit_and_bootstrap(self):
        with cudaSession() as cp:
            M, N, K = 19, 11, 3
            G = packedGenotypes(np.full((M, (N + 3) // 4), 255, dtype=np.uint8), N)
            P, Q, nrm = np.full((M, K), 0.4), np.full((N, K), 1.0 / K), np.full(N, 2.0 * M)
            run = {"iter": 1, "check": 1, "tole": 1e-10, "quiet": True}
            with (
                ExitStack() as stack,
                patch.object(gpu, "_deviceData", wraps=gpu._deviceData) as copy,
            ):
                gpu._cudaScope(cp, stack, 1)
                gpu._cudaInput(G)
                a, b = P.copy(), Q.copy()
                res = gpu.sqpRun(G, a, b, nrm, None, run)
                c, d = P.copy(), Q.copy()
                got = gpu.sqpRun(G, c, d, nrm, None, run)
                self.assertEqual(got["like"], res["like"])
                np.testing.assert_array_equal(c, a)
                np.testing.assert_array_equal(d, b)
                D = gpu._bootBackend(cp, np, G, a, b, None, {})
                self.assertIs(D["G"], gpu._CUDA_SCOPE.get()["input"])
                self.assertEqual(copy.call_count, 1)
                X = kernels.foldView(G, 0, 3, 42)
                self.assertIsNot(gpu._residentInput(cp, X), D["G"])
                self.assertEqual(copy.call_count, 2)

    def test_cuda_streamed_fit_reuses_filled_prefix_and_copies_only_tail(self):
        with cudaSession() as cp:
            M, N, K = 31, 11, 3
            G = packedGenotypes(np.full((M, (N + 3) // 4), 255, dtype=np.uint8), N, mapped=True)
            P, Q = np.full((M, K), 0.4), np.full((N, K), 1.0 / K)
            with ExitStack() as stack:
                gpu._cudaScope(cp, stack, 1)
                gpu._cudaInput(G)
                state = gpu._CUDA_SCOPE.get()
                D = gpu._streamedBackend(cp, np, G, P, Q, max_bytes=24, exact=True, prefetch=True)
                D.update(G_cache=cp.empty((13, 3), cp.uint8), cache_rows=13)
                L = gpu._streamedLikelihood(D, D["P"], D["Q"])
                self.assertTrue(D["cache_ready"])
                state.update(input=D["G_cache"], device=cp.cuda.Device().id)
                del D
                D = gpu._streamedBackend(cp, np, G, P, Q, max_bytes=24, exact=True, prefetch=True)
                self.assertIs(D["G_cache"], state["input"])
                self.assertTrue(D["cache_ready"])
                with patch.object(gpu, "_copyRows", wraps=gpu._copyRows) as copy:
                    self.assertEqual(gpu._streamedLikelihood(D, D["P"], D["Q"]), L)
                self.assertEqual(sum(len(c.args[0]) for c in copy.call_args_list), 31 - 13)


if __name__ == "__main__":
    unittest.main()
