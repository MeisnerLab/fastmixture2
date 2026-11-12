"""Check bounded subset refinement and fixed-Q CUDA projection."""

__author__ = "Jonas Meisner"

import os
import tempfile
import unittest
import weakref
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from helpers import assertValid, loadCupy, makeEmFixture, packGenotypes, sharedAls, writePlink

from fastmixture2 import defaults, functions, gpu, kernels, plink, shared, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Copy CPU-backed CUDA outputs into host arrays
class Array(np.ndarray):
    def get(self, *, out):
        np.copyto(out, self)


### Check projection buffering against the synchronous CUDA products
class ProjectionBufferTest(unittest.TestCase):
    def test_narrow_mapped_projection_keeps_direct_buffers(self):
        cp = loadCupy()
        try:
            G, _, Q, _ = makeEmFixture("packed", 139, 137, 5)
            G["mapped"] = True
            f = np.empty(139, np.float32)
            kernels.estimateFreq(G, f)
            with patch.object(defaults, "SVD_CHUNK_MARKERS", 17):
                T = gpu._svdTiles(cp, np, G, f, 5, defaults.GPU_SVD_WORKSPACE_BYTES)
                with patch.object(
                    gpu, "_projectBuffered", side_effect=AssertionError("Small tile")
                ):
                    p = gpu._projectP(cp, np, utils, T, Q)
                self.assertEqual(T["chunk"], 17)
                assertValid(p, Q)
        finally:
            gpu._releaseCuda(cp)

    def test_buffered_projection_preserves_bits_masks_tails_and_input_layouts(self):
        cp = loadCupy()
        try:
            for kind in ("packed", "likelihood"):
                for K in (3, 10, 32, 128):
                    G, _, Q, _ = makeEmFixture(kind, 139, 137, K)
                    f = np.empty(139, np.float32)
                    kernels.estimateFreq(G, f)
                    f.setflags(write=False)
                    Q.setflags(write=False)
                    inputs = [G]
                    if kind == "packed":
                        B = G["data"]
                        inputs.append(
                            kernels.packedGenotypes(
                                plink.packedFiles([B[:19].copy(), B[19:93].copy(), B[93:].copy()]),
                                137,
                            )
                        )
                    for X in inputs:
                        X = {**X, "mapped": True}
                        cap = 17 * (16 if kind == "likelihood" else 4) * 137
                        T = gpu._svdTiles(cp, np, X, f, K, cap)
                        ref = gpu._projectP(cp, np, utils, {**T, "mapped": False}, Q)
                        for custom in (False, True):
                            stream = (
                                cp.cuda.Stream(non_blocking=True) if custom else cp.cuda.Stream.null
                            )
                            with (
                                self.subTest(
                                    kind=kind, K=K, parts=isinstance(X["data"], dict), custom=custom
                                ),
                                stream,
                            ):
                                with patch.object(
                                    gpu, "_projectBuffered", wraps=gpu._projectBuffered
                                ) as buffered:
                                    p = gpu._projectP(cp, np, utils, T, Q)
                                buffered.assert_called_once()
                                np.testing.assert_array_equal(p, ref)
                                assertValid(p, Q)
                        del T
                        gpu._releaseCuda(cp)
        finally:
            gpu._releaseCuda(cp)

    def test_buffered_projection_falls_back_after_allocation_failures(self):
        cp = loadCupy()
        try:
            G, _, Q, _ = makeEmFixture("packed", 139, 137, 5)
            G["mapped"] = True
            f = np.empty(139, np.float32)
            kernels.estimateFreq(G, f)
            T = gpu._svdTiles(cp, np, G, f, 5, 17 * 4 * 137)
            ref = gpu._projectP(cp, np, utils, {**T, "mapped": False}, Q)
            with patch.object(cp.cuda, "alloc_pinned_memory", side_effect=MemoryError):
                np.testing.assert_array_equal(gpu._projectP(cp, np, utils, T, Q), ref)
            with patch.object(cp.cuda.runtime, "memGetInfo", return_value=(0, 16 << 30)):
                np.testing.assert_array_equal(gpu._projectP(cp, np, utils, T, Q), ref)
        finally:
            gpu._releaseCuda(cp)


### Build complete genotypes and independent fixed-Q projection targets
def fixture(K=5, singular=False):
    rng = np.random.default_rng(781)
    g = rng.integers(0, 3, (139, 53), dtype=np.uint8)
    q = rng.dirichlet(np.full(K, 0.7), g.shape[1])
    if singular:
        q[:, -1] = q[:, -2]
        q /= q.sum(axis=1, keepdims=True)
    f = (g.mean(axis=1) * 0.5).astype(np.float32)
    c = g.astype(float) - 2.0 * f[:, None]
    p = f[:, None] + 0.5 * c @ np.linalg.pinv(q, rcond=defaults.ALS_RCOND).T
    return g, q, f, np.clip(p, 1e-5, 1.0 - 1e-5)


### Check projection algebra and bounded products without CUDA
class SubsetPlanTest(unittest.TestCase):
    def test_handoff_status_does_not_claim_convergence_or_stall(self):
        out = StringIO()
        with redirect_stdout(out):
            functions.printStatus("subset handoff")
        self.assertIn("Continuing with all markers.", out.getvalue())
        self.assertNotIn("Converged", out.getvalue())
        self.assertNotIn("stalled", out.getvalue())

    def test_initialization_rejects_k_above_markers_before_cuda(self):
        G = packGenotypes(np.ones((2, 53), dtype=np.uint8))
        with patch.object(gpu, "_loadCupy") as load:
            with self.assertRaisesRegex(ValueError, "matrix dimensions"):
                gpu.initializeUnsupervised(G, 3, np.random.default_rng(1))
            load.assert_not_called()

    def test_invalid_frequency_shapes_are_rejected_before_cuda(self):
        G = packGenotypes(np.ones((97, 53), dtype=np.uint8))
        for f in (np.ones(1), np.ones((97, 1)), np.ones(98)):
            with self.subTest(shape=f.shape), patch.object(gpu, "_loadCupy") as load:
                with self.assertRaisesRegex(ValueError, "frequencies"):
                    gpu.initializeUnsupervised({**G, "freq": f}, 3, np.random.default_rng(1))
                load.assert_not_called()

    def test_subset_inherits_only_fit_limits_and_releases_svd_tiles(self):
        M, N, K, m = 23, 13, 6, 10
        g = (np.arange(M * N).reshape(M, N) % 3).astype(np.uint8)
        G = packGenotypes(g)
        f = np.full(M, 0.5, dtype=np.float32)
        s = utils.initializationMarkers(M, m, np.random.default_rng(1))
        p = np.full((m, K), 0.4)
        q = np.full((N, K), 1.0 / K)
        full = np.full((M, K), 0.6)
        refs, calls, want = [], [], {}

        def tiles(_cp, _np, X, freq, k, _limit):
            a = np.empty((2, N), dtype=np.float32)
            refs.append(weakref.ref(a))
            return {"M": X["data"].shape[0], "N": N, "chunk": 2, "X": a, "f_host": freq}

        def svd(_cp, _np, T, selected, rank, _power, _rng, progress=None):
            n = T["M"] if selected is None else len(selected)
            self.assertEqual(n, m)
            self.assertEqual(rank, K - 1)
            self.assertEqual(_power, defaults.SVD_POWER_ITERATIONS)
            return np.ones((m, rank)), np.ones(rank), np.ones((N, rank))

        def factor(*_args, **_kw):
            self.assertTrue(all(r() is None for r in refs))
            release.assert_called_once_with(np, sync=False)
            return p, q

        def fit(X, P, Q, nrm, y, run, subset=False):
            self.assertTrue(subset)
            self.assertTrue(all(r() is None for r in refs))
            np.testing.assert_array_equal(X["data"], G["data"][s])
            np.testing.assert_array_equal(nrm, np.full(N, 2.0 * m))
            self.assertIsNone(y)
            self.assertIs(P, p)
            self.assertIs(Q, q)
            self.assertEqual(
                run,
                {
                    "iter": 7,
                    "tole": 3e-11,
                    "check": 1,
                    "quiet": True,
                    "gpu": False,
                    "scratch_log": messages.append,
                },
            )
            P[:] = np.linspace(0.1, 0.9, m * K).reshape(m, K)
            Q[0] = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3]
            want["Q"] = Q.copy()
            calls.append(True)
            return {"iter": 2, "like": -100.0, "conv": True, "status": "converged", "elapsed": 0.1}

        messages = []
        run = {"iter": 7, "tole": 3e-11, "save": object(), "off": 20, "log": messages.append}
        with (
            patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 1),
            patch.object(defaults, "INITIALIZATION_MARKERS", m),
            patch.object(gpu, "_svdTiles", new=tiles),
            patch.object(gpu, "_randomSVD", new=svd),
            patch.object(gpu, "_releaseCuda") as release,
            patch.object(utils, "factorALS", new=factor),
            patch.object(utils, "factorSub", side_effect=AssertionError("full ALS")),
            patch.object(gpu, "_projectSVD", side_effect=AssertionError("full SVD projection")),
            patch.object(gpu, "_projectP", return_value=full) as project,
            patch.object(gpu, "sqpRun", new=fit),
            patch.object(shared, "countPackedRows", wraps=shared.countPackedRows),
        ):
            P, Q = gpu._initializeUnsupervised(
                np, np, utils, G, K, np.random.default_rng(1), True, f, run
            )
        self.assertEqual(calls, [True])
        self.assertIs(P, full)
        self.assertIs(Q, q)
        keep = np.ones(M, dtype=bool)
        keep[s] = False
        np.testing.assert_array_equal(P[s], p)
        np.testing.assert_array_equal(P[keep], np.full((M - m, K), 0.6))
        np.testing.assert_array_equal(Q, want["Q"])
        self.assertEqual(project.call_count, 1)
        self.assertIn("init", run)
        self.assertEqual(len(messages), 1)
        self.assertTrue(messages[0].startswith("Subset refinement:"))

    def test_projection_matches_centered_least_squares_and_qr_fallback(self):
        for singular in (False, True):
            g, q, f, ref = fixture(singular=singular)
            before = q.copy()
            q.setflags(write=False)
            shapes = []

            def empty(shape, **kw):
                shapes.append(shape)
                return np.empty(shape, **kw).view(Array)

            cp = SimpleNamespace(float32=np.float32, asarray=np.asarray, empty=empty)
            cp.matmul = np.matmul
            tiles = {"M": g.shape[0], "N": g.shape[1], "chunk": 13, "f_host": f}
            seen = []

            def rows(T):
                self.assertIs(T, tiles)
                for b in range(0, g.shape[0], T["chunk"]):
                    e = min(b + T["chunk"], g.shape[0])
                    seen.append((b, e))
                    yield b, e, g[b:e].astype(np.float32) - 2.0 * f[b:e, None]

            with (
                self.subTest(singular=singular),
                patch.object(gpu, "_svdRows", side_effect=rows),
                patch.object(np.linalg, "qr", wraps=np.linalg.qr) as qr,
            ):
                p = gpu._projectP(cp, np, utils, tiles, q)
            self.assertEqual(qr.call_count, int(singular))
            self.assertEqual(p.dtype, np.float64)
            self.assertEqual(shapes, [(tiles["chunk"], q.shape[1])])
            self.assertEqual(seen[-1], (130, 139))
            np.testing.assert_allclose(p, ref, atol=2e-6, rtol=0)
            np.testing.assert_array_equal(q, before)
            assertValid(p, q)

    def test_shared_marker_count_preserves_likelihood_and_missing_starts(self):
        M, N, K, m = 67, 43, 3, 20
        g = (np.arange(M * N).reshape(M, N) % 3).astype(np.uint8)
        called = packGenotypes(g)
        g[0, 0] = 9
        missing = packGenotypes(g)
        gl = kernels.likelihoodData(np.full((M, N, 3), 1 / 3, dtype=np.float32))
        f = np.full(M, 0.5, dtype=np.float32)
        p, q = np.full((M, K), 0.4), np.full((N, K), 1.0 / K)
        seen = []

        def svd(_cp, _np, T, s, rank, power, _rng, progress=None):
            n = M if s is None else len(s)
            seen.append((mode, n, power))
            return np.ones((n, rank)), np.ones(rank), np.ones((N, rank))

        def cpu_svd(X, freq, rank, markers, chunk, power, rng, s, progress=None):
            seen.append((mode, markers, power))
            return np.ones((markers, rank)), np.ones(rank), np.ones((N, rank))

        def factor(U, *_args, **_kw):
            return p[: U.shape[0]].copy(), q.copy()

        with (
            patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 1),
            patch.object(defaults, "INITIALIZATION_MARKERS", m),
            patch.object(defaults, "SVD_POWER_ITERATIONS", 7),
            patch.object(gpu, "_svdTiles", return_value={}),
            patch.object(gpu, "_randomSVD", side_effect=svd),
            patch.object(gpu, "_projectSVD", return_value=np.ones((M, K - 1))),
            patch.object(gpu, "_projectP", return_value=p),
            patch.object(utils, "factorALS", side_effect=factor),
            patch.object(utils, "factorSub", return_value=(p, q)),
            patch.object(utils, "factorSubStream", return_value=(p, q)),
            patch.object(utils, "randomSVD", side_effect=cpu_svd),
            patch.object(utils, "_projectP", return_value=p),
            patch.object(functions, "sqpRun", return_value={"iter": 1}) as cpu_fit,
            patch.object(gpu, "sqpRun", return_value={"iter": 1}) as fit,
            patch.object(gpu, "likelihoodRun", return_value={"iter": 1}) as gl_fit,
            patch.object(functions, "likelihoodRun", return_value={"iter": 1}) as cpu_gl_fit,
            patch.object(shared, "countPackedRows", wraps=shared.countPackedRows),
        ):
            for mode, G in (("CUDA called", called), ("CUDA missing", missing), ("CUDA GL", gl)):
                P, Q = gpu._initializeUnsupervised(
                    np, np, utils, G, K, np.random.default_rng(1), True, f.copy()
                )
                assertValid(P, Q)
            for mode, G in (("CPU called", called), ("CPU missing", missing), ("CPU GL", gl)):
                P, Q = utils.initializeUnsupervised({**G, "freq": f}, K, np.random.default_rng(1))
                assertValid(P, Q)
            self.assertEqual(fit.call_count, 2)
            self.assertEqual(cpu_fit.call_count, 2)
            self.assertEqual(gl_fit.call_count, 1)
            self.assertEqual(cpu_gl_fit.call_count, 1)
            for stage in (fit, cpu_fit, gl_fit, cpu_gl_fit):
                self.assertTrue(all(call.kwargs["subset"] for call in stage.call_args_list))
        self.assertEqual(
            seen,
            [
                ("CUDA called", m, 7),
                ("CUDA missing", m, 7),
                ("CUDA GL", m, 7),
                ("CPU called", m, 7),
                ("CPU missing", m, 7),
                ("CPU GL", m, 7),
            ],
        )

    def test_refinement_gates_preserve_other_initializers(self):
        N, m = 21, 20
        cases = (
            (43, "two components", False, False, 120, m, 2, True, 1),
            (43, "three components", False, False, 120, m, 3, True, 1),
            (43, "complete", False, False, 120, m, 6, True, 1),
            (43, "five components", False, False, 120, m, 5, True, 1),
            (43, "mid components", False, False, 120, m, 16, True, 1),
            (43, "high components", False, False, 120, m, 17, True, 1),
            (43, "missing", False, True, 120, m, 6, True, 1),
            (43, "likelihood", True, False, 5040, m, 6, True, 0),
            (43, "GL budget", True, False, 5039, m, 6, True, 0),
            (43, "packed budget", False, False, 119, m, 6, True, 1),
            (43, "all markers", False, False, 120, 43, 6, False, 0),
            (43, "small samples", False, False, 120, m, 6, False, 0),
            (43, "one ancestry", False, False, 120, m, 1, False, 0),
            (43, "no iterations", False, False, 120, m, 6, False, 0),
            (2 * m - 1, "large subset", False, False, 120, m, 6, True, 1),
            (2 * m, "half panel", False, False, 120, m, 6, True, 1),
        )
        for M, name, gl, missing, budget, markers, K, refine, scans in cases:
            f = np.full(M, 0.5, dtype=np.float32)
            g = (np.arange(M * N).reshape(M, N) % 3).astype(np.uint8)
            if missing:
                g[0, 0] = 9
            if gl:
                G = kernels.likelihoodData(np.full((M, N, 3), 1 / 3, dtype=np.float32))
            else:
                G = packGenotypes(g)
            p = np.full((M, K), 0.4)
            q = np.full((N, K), 1.0 / K)

            def svd(_cp, _np, T, s, rank, _power, _rng, progress=None):
                n = M if s is None else len(s)
                self.assertEqual(n, markers if refine else defaults.initializationMarkerCount(M))
                self.assertEqual(_power, defaults.SVD_POWER_ITERATIONS)
                return np.ones((n, rank)), np.ones(rank), np.ones((N, rank))

            def factor(U, *_args, **_kw):
                return p[: U.shape[0]].copy(), q.copy()

            with (
                self.subTest(case=name),
                patch.object(
                    defaults, "GPU_SVD_MIN_SAMPLES", N + 1 if name == "small samples" else 1
                ),
                patch.object(defaults, "INITIALIZATION_MARKERS", markers),
                patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", budget),
                patch.object(gpu, "_svdTiles", return_value={}),
                patch.object(gpu, "_randomSVD", side_effect=svd) as spectral,
                patch.object(gpu, "_projectSVD", return_value=np.ones((M, K - 1))),
                patch.object(gpu, "_projectP", return_value=p) as project,
                patch.object(utils, "factorALS", side_effect=factor),
                patch.object(utils, "factorSub", return_value=(p, q)),
                patch.object(utils, "initializeUnsupervised", return_value=(p, q)) as cpu,
                patch.object(gpu, "sqpRun", return_value={"iter": 1, "like": -10.0}) as fit,
                patch.object(
                    gpu, "likelihoodRun", return_value={"iter": 1, "like": -10.0}
                ) as gl_fit,
                patch.object(shared, "countPackedRows", wraps=shared.countPackedRows) as count,
            ):
                P, Q = gpu._initializeUnsupervised(
                    np,
                    np,
                    utils,
                    G,
                    K,
                    np.random.default_rng(1),
                    True,
                    f.copy(),
                    {"iter": 0} if name == "no iterations" else None,
                )
                self.assertEqual((gl_fit if gl else fit).call_count, int(refine))
                self.assertEqual(project.call_count, int(refine))
                self.assertEqual(count.call_count, scans)
                self.assertEqual(cpu.call_count, int(name == "small samples"))
                if name == "small samples":
                    np.testing.assert_array_equal(cpu.call_args.args[0]["freq"], f)
                    self.assertEqual(cpu.call_args.kwargs["limit"], budget)
                if K == 1:
                    spectral.assert_not_called()
                    np.testing.assert_array_equal(P[:, 0], f.astype(float))
                    np.testing.assert_array_equal(Q, np.ones((N, 1)))
                if refine:
                    opts = (gl_fit if gl else fit).call_args.args[5]
                    self.assertEqual(opts["iter"], 1000)
                    self.assertEqual(opts["tole"], defaults.OPTIMIZER_TOLERANCE)
            self.assertEqual(P.shape, (M, K))
            self.assertEqual(Q.shape, (N, K))
            assertValid(P, Q)


### Check actual packed decoding and cuBLAS projection with marker tails
class SubsetCudaTest(unittest.TestCase):
    def test_initialization_progress_preserves_cuda_fits_and_projection(self):
        loadCupy()
        for kind in ("packed", "likelihood"):
            G, _, _, _ = makeEmFixture(kind, 139, 321, 3)
            seen = []
            run = dict(seed=81, iter=1, tole=1e-10, check=1, quiet=True)
            with (
                self.subTest(kind=kind),
                patch.object(defaults, "INITIALIZATION_MARKERS", 43),
                patch.object(defaults, "INITIALIZATION_SAMPLES", 31),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                patch.object(defaults, "ALS_MAX_ITERATIONS", 2),
                patch.object(utils, "factorALS", side_effect=sharedAls()),
            ):
                ref = gpu.initializeUnsupervised(G, 3, np.random.default_rng(81), run=run.copy())
                run["progress"] = lambda *args: seen.append(args)
                out = gpu.initializeUnsupervised(G, 3, np.random.default_rng(81), run=run)
                for a, b in zip(out, ref, strict=True):
                    np.testing.assert_allclose(a, b, atol=3e-6, rtol=3e-6)
                for name in (
                    "SVD passes",
                    "ALS",
                    "Subset copy",
                    "Subset SQP",
                    "Sample projection",
                    "Full-marker projection",
                ):
                    self.assertTrue(any(x[0] == name for x in seen))

    def test_subset_handoff_keeps_accepted_state_without_em_maps(self):
        cp = loadCupy()
        rng = np.random.default_rng(492)
        b = rng.integers(0, 256, (617, 75), dtype=np.uint8)
        g = kernels.packedGenotypes(b, 300)
        nrm = np.full(300, 1234.0)
        shared.countPackedRows(b, nrm, 300)
        p0 = np.clip(rng.random((617, 5)), 1e-5, 1.0 - 1e-5)
        q0 = rng.random((300, 5))
        q0 /= q0.sum(axis=1, keepdims=True)
        proposal, resident = gpu._sqpProposal, gpu._residentBackend
        try:
            for exact, streamed in ((a, b) for a in (False, True) for b in (False, True)):
                for mode in (
                    "small gain",
                    "rejected proposal",
                    "nonfinite proposal",
                    "iteration budget",
                ):
                    calls, expected = [], {}

                    def step(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed=False, tol=0.0):
                        self.assertEqual(mixed, not exact)
                        calls.append(True)
                        L1, first = proposal(cp, D, p, q, p1, p2, q1, q2, Z, L, mixed, fixed, tol)
                        if mode == "rejected proposal":
                            return L - 1.0, first
                        if mode == "nonfinite proposal":
                            return np.nan, first
                        expected.update(
                            p=cp.asnumpy(p1 if first else p2),
                            q=cp.asnumpy(q1 if first else q2),
                            like=L1,
                        )
                        return L1, first

                    opt = {
                        "iter": 2 if exact else 5,
                        "tole": 1e9 if mode == "small gain" else 0.0,
                        "check": 1,
                        "quiet": True,
                    }
                    before = opt.copy()
                    p, q = p0.copy(), q0.copy()
                    with (
                        self.subTest(exact=exact, streamed=streamed, mode=mode),
                        patch.object(gpu, "_sqpProposal", side_effect=step),
                        patch.object(
                            gpu, "_emProposal", side_effect=AssertionError("Subset EM/QN")
                        ),
                        patch.object(
                            gpu,
                            "_residentBackend",
                            wraps=resident,
                            side_effect=cp.cuda.memory.OutOfMemoryError(1, 1) if streamed else None,
                        ),
                    ):
                        res = gpu.sqpRun(g, p, q, nrm, None, opt, subset=True)
                        limit = exact and mode == "iteration budget"
                        self.assertEqual(
                            res["status"], "iteration limit" if limit else "subset handoff"
                        )
                        self.assertFalse(res["conv"])
                        self.assertEqual(opt, before)
                        if mode in ("rejected proposal", "nonfinite proposal"):
                            np.testing.assert_array_equal(p, p0)
                            np.testing.assert_array_equal(q, q0)
                        else:
                            np.testing.assert_array_equal(p, expected["p"])
                            np.testing.assert_array_equal(q, expected["q"])
                            self.assertEqual(res["like"], expected["like"])
                        self.assertEqual(
                            len(calls), (2 if exact else 3) if mode == "iteration budget" else 1
                        )
                        assertValid(p, q)

            for it in (2, 5):
                opt = {"iter": it, "tole": 1e9, "check": 1, "quiet": True}
                p, q = p0.copy(), q0.copy()
                gpu.sqpRun(g, p, q, nrm, None, opt, subset=True)
                p, q = p0.copy(), q0.copy()
                with (
                    patch.object(gpu, "_sqpProposal", wraps=proposal) as maps,
                    patch.object(gpu, "_emProposal", wraps=gpu._emProposal) as em,
                ):
                    res = gpu.sqpRun(g, p, q, nrm, None, opt)
                self.assertTrue(res["conv"])
                self.assertTrue(any(not call.args[10] for call in maps.call_args_list))
                self.assertGreater(em.call_count, 0)
        finally:
            gpu._releaseCuda(cp)

    def test_initializer_gate_preserves_cached_frequencies_in_both_formats(self):
        loadCupy()
        for gl in (False, True):
            for N in (52, 53):
                for readonly in (False, True):
                    rng = np.random.default_rng(37)
                    g = rng.integers(0, 3, size=(97, N), dtype=np.uint8)
                    if gl:
                        L = np.full((97, N, 3), 0.05, dtype=np.float32)
                        for a in range(3):
                            L[:, :, a][g == a] = 0.9
                        G = kernels.likelihoodData(L)
                    else:
                        G = packGenotypes(g)
                    G["freq"] = np.full(97, 0.49, dtype=np.float32)
                    G["freq"][:3] = [-1.0, 0.0, 1.0]
                    G["freq"].setflags(write=not readonly)
                    original = G["freq"].copy()
                    expected = original.copy()
                    utils.prepareFrequencies(expected, False)
                    with (
                        patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 53),
                        patch.object(defaults, "INITIALIZATION_MARKERS", 97),
                        patch.object(defaults, "ALS_MAX_ITERATIONS", 2),
                        patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                        patch.object(utils, "_factorALS", wraps=utils._factorALS) as als,
                        patch.object(gpu, "_randomSVD", wraps=gpu._randomSVD) as svd,
                        patch.object(gpu, "_svdFrequencies", side_effect=AssertionError("cache")),
                        patch.object(
                            utils, "prepareFrequencies", wraps=utils.prepareFrequencies
                        ) as prep,
                    ):
                        p, q = gpu.initializeUnsupervised(
                            G, 3, np.random.default_rng(7), strict=False
                        )
                        self.assertEqual(svd.call_count, int(N >= 53))
                        self.assertEqual(als.call_count, 1)
                        np.testing.assert_array_equal(prep.call_args.args[0], expected)
                    np.testing.assert_array_equal(G["freq"], original)
                    with self.subTest(gl=gl, N=N, readonly=readonly):
                        self.assertEqual(p.shape, (97, 3))
                        self.assertEqual(q.shape, (N, 3))
                        assertValid(p, q)
                        self.assertTrue(np.isfinite(kernels.loglikeMissing(G, p, q)))

    def test_cli_keeps_subset_logs_and_checkpoints_separate(self):
        cp = loadCupy()
        rng = np.random.default_rng(784)
        M, N, K, m = 139, 53, 6, 67
        g = rng.integers(0, 3, (M, N), dtype=np.uint8)
        seen = []
        sqp = gpu.sqpRun

        def fit(G, P, Q, nrm, y, run, L0=None, fixed=False, subset=False):
            res = sqp(G, P, Q, nrm, y, run, L0=L0, fixed=fixed, subset=subset)
            seen.append((P.shape[0], run.copy(), res, subset))
            return res

        try:
            with tempfile.TemporaryDirectory() as dr:
                root = Path(dr)
                prefix, output, ckpt = root / "panel", root / "fit", root / "fit.npz"
                writePlink(prefix, g)
                threads = os.environ.get("OMP_NUM_THREADS", "1")
                args = ["--bfile", str(prefix), "--K", str(K), "--gpu", "--iter", "3"]
                args += ["--tole", "0", "--threads", threads, "--checkpoint", str(ckpt)]
                args += ["--out", str(output)]
                args = buildParser().parse_args(args)
                console = StringIO()
                with (
                    patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 1),
                    patch.object(defaults, "INITIALIZATION_MARKERS", m),
                    patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
                    patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                    patch.object(gpu, "sqpRun", side_effect=fit),
                    patch.object(app, "saveCheckpoint", wraps=app.saveCheckpoint) as save,
                    patch.object(shared, "countPackedRows", wraps=shared.countPackedRows),
                    redirect_stdout(console),
                ):
                    app.main(args)
                self.assertEqual([x[0] for x in seen], [m, M])
                self.assertEqual([x[3] for x in seen], [True, False])
                self.assertEqual(seen[0][2]["status"], "subset handoff")
                self.assertNotIn("save", seen[0][1])
                self.assertNotIn("off", seen[0][1])
                self.assertNotIn("log", seen[0][1])
                self.assertIn("save", seen[1][1])
                self.assertGreater(save.call_count, 0)
                for call in save.call_args_list:
                    self.assertEqual(call.args[1].shape, (M, K))
                    self.assertEqual(call.args[2].shape, (N, K))
                    self.assertLessEqual(call.args[4], 3)
                p, q, like, it = app.loadCheckpoint(
                    ckpt, M, N, K, "unsupervised", 42, source=app.inputKey(args)
                )
                assertValid(p, q)
                self.assertEqual(it, seen[1][2]["iter"])
                np.testing.assert_allclose(
                    like, kernels.loglikeMissing(packGenotypes(g), p, q), atol=1e-7, rtol=2e-13
                )
                text = Path(f"{output}.K{K}.s42.log").read_text()
                self.assertEqual(text.count("ALS iterations:"), 1)
                self.assertRegex(text, r"ALS iterations: [1-3]\n")
                self.assertEqual(text.count("Subset refinement:"), 1)
                self.assertIn(f"Subset refinement: {m} SNPs |", text)
                self.assertEqual(text.count("power iterations"), 1)
                self.assertEqual(text.count("Optimizer: Bounded SQP/ZAL"), 1)
                self.assertEqual(text.count("Optimizer elapsed:"), 1)
                self.assertEqual(console.getvalue().count("Initial log-likelihood:"), 1)
        finally:
            gpu._releaseCuda(cp)

    def test_projection_matches_float64_reference_and_allele_flips(self):
        cp = loadCupy()
        try:
            cases = ((2, False), (5, False), (9, False), (17, False), (32, False), (5, True))
            for K, singular in cases:
                g, q, f, ref = fixture(K, singular)
                before = q.copy()
                G = packGenotypes(g)
                tiles = gpu._svdTiles(cp, np, G, f, K, 13 * 4 * g.shape[1])
                with self.subTest(K=K, singular=singular):
                    p = gpu._projectP(cp, np, utils, tiles, q)
                    self.assertEqual(tiles["chunk"], 13)
                    self.assertEqual(p.dtype, np.float64)
                    np.testing.assert_allclose(p, ref, atol=3e-6, rtol=0)
                    np.testing.assert_array_equal(q, before)
                    assertValid(p, q)
                    flipped = gpu._svdTiles(
                        cp, np, packGenotypes(2 - g), 1.0 - f, K, 13 * 4 * g.shape[1]
                    )
                    p1 = gpu._projectP(cp, np, utils, flipped, q)
                    np.testing.assert_allclose(p1, 1.0 - p, atol=3e-6, rtol=0)
        finally:
            gpu._releaseCuda(cp)

    def test_initializer_matches_explicit_seeded_subset_refinement(self):
        cp = loadCupy()
        cases = [(K, 139, 53, 67, 3) for K in (2, 3, 5, 9, 16, 32)]
        cases.append((128, 263, 137, 131, 1))
        cases.append((128, 263, 137, 131, 3))
        try:
            for K, M, N, m, it in cases:
                rng = np.random.default_rng(782)
                g = rng.integers(0, 3, (M, N), dtype=np.uint8)
                G = packGenotypes(g)
                f = (g.mean(axis=1) * 0.5).astype(np.float32)
                G["freq"] = f
                s = utils.initializationMarkers(M, m, np.random.default_rng(783))
                sub = packGenotypes(g[s])
                sub["freq"] = f[s].copy()
                run = {"iter": it, "tole": 7e-10, "quiet": True, "check": 1}
                r0, r1 = np.random.default_rng(783), np.random.default_rng(783)
                with (
                    self.subTest(K=K),
                    patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 1),
                    patch.object(defaults, "INITIALIZATION_MARKERS", m),
                    patch.object(defaults, "ALS_MAX_ITERATIONS", it),
                    patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                    patch.object(utils, "factorALS", side_effect=sharedAls()) as als,
                ):
                    p0, q0 = gpu.initializeUnsupervised(sub, K, r0)
                    gpu.sqpRun(sub, p0, q0, np.full(N, 2.0 * m), None, run.copy(), subset=True)
                    tiles = gpu._svdTiles(cp, np, G, f, K, defaults.GPU_SVD_WORKSPACE_BYTES)
                    ps = p0
                    p0 = gpu._projectP(cp, np, utils, tiles, q0)
                    p0[s] = ps
                    del ps
                    del tiles
                    p, q = gpu.initializeUnsupervised(G, K, r1, run=run)
                    self.assertEqual(als.call_count, 2)
                    np.testing.assert_allclose(p, p0, atol=2e-6, rtol=0)
                    np.testing.assert_allclose(q, q0, atol=2e-6, rtol=0)
                    self.assertEqual(r0.bit_generator.state, r1.bit_generator.state)
                    self.assertEqual(p.dtype, np.float64)
                    self.assertEqual(q.dtype, np.float64)
                    assertValid(p, q)
        finally:
            gpu._releaseCuda(cp)
