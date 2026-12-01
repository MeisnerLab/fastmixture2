"""CUDA tests for SVD caching, buffered projection, and subset initialization."""

__author__ = "Jonas Meisner"

import os
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import (
    _unpack,
    assertSvd,
    assertValid,
    calledToLikelihood,
    cudaSession,
    makeEmFixture,
    makeProjectionFixture,
    packGenotypes,
    sharedAls,
    writeBeagle,
    writePlink,
)

from fastmixture2 import defaults, gpu, kernels, plink, shared, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Check projection buffering against synchronous CUDA products
class ProjectionBufferTest(unittest.TestCase):
    def test_packed_projection_matches_float64_without_a_dense_tile(self):
        with cudaSession() as cp:
            M, N, K = 71, 2051, 5
            G, _, Q, rng = makeEmFixture("packed", M, N, K)
            B = G["data"]
            G = kernels.packedGenotypes(plink.packedFiles((B[:29], B[29:])), N, mapped=True)
            f = np.empty(M, np.float32)
            kernels.estimateFreq(G, f)
            T = gpu._svdTiles(cp, np, G, f, K, 13 * 4 * N, project=True)
            self.assertIsNone(T["X"])
            ref = utils._projectP(G, f, Q)
            with patch.object(gpu, "_svdCenter", side_effect=AssertionError("Decoded tile")):
                p = gpu._projectP(cp, np, utils, T, Q)
                q = gpu._projectP(cp, np, utils, {**T, "mapped": False}, Q)
                V = rng.standard_normal((N, K), dtype=np.float32) / np.sqrt(np.float32(N))
                S = np.arange(1, K + 1, dtype=np.float32)
                u = gpu._projectSVD(cp, np, T, S, V)
            np.testing.assert_array_equal(p, q)
            np.testing.assert_allclose(p, ref, atol=3e-6, rtol=0)
            X = np.empty((M, N), np.float32)
            utils._centeredChunk(G, X, f, 0)
            np.testing.assert_allclose(u, X.astype(np.float64) @ (V / S), atol=3e-6, rtol=0)

    def test_narrow_mapped_projection_keeps_direct_buffers(self):
        with cudaSession() as cp:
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

    def test_buffered_projection_preserves_bits_masks_tails_and_input_layouts(self):
        with cudaSession() as cp:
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

    def test_buffered_projection_falls_back_after_allocation_failures(self):
        with cudaSession() as cp:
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


### Check actual packed decoding, subset refinement, and cuBLAS projection with marker tails
class SubsetCudaTest(unittest.TestCase):
    def test_initialization_logging_preserves_cuda_fits_and_projection(self):
        with cudaSession():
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
                    ref = gpu.initializeUnsupervised(
                        G, 3, np.random.default_rng(81), run=run.copy()
                    )
                    run["log"] = seen.append
                    out = gpu.initializeUnsupervised(G, 3, np.random.default_rng(81), run=run)
                    for a, b in zip(out, ref, strict=True):
                        np.testing.assert_allclose(a, b, atol=3e-6, rtol=3e-6)
                    self.assertEqual(sum(x.startswith("ALS iterations:") for x in seen), 1)
                    self.assertTrue(any(x.startswith("Subset refinement:") for x in seen))

    def test_subset_handoff_keeps_accepted_state_without_em_maps(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(492)
            b = rng.integers(0, 256, (617, 75), dtype=np.uint8)
            g = kernels.packedGenotypes(b, 300)
            nrm = np.full(300, 1234.0)
            shared.countPackedRows(b, nrm, 300)
            p0 = np.clip(rng.random((617, 5)), 1e-5, 1.0 - 1e-5)
            q0 = rng.random((300, 5))
            q0 /= q0.sum(axis=1, keepdims=True)
            proposal, resident = gpu._sqpProposal, gpu._residentBackend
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
                self.assertTrue(any(not c.args[10] for c in maps.call_args_list))
                self.assertGreater(em.call_count, 0)

    def test_initializer_gate_preserves_cached_frequencies_in_both_formats(self):
        with cudaSession():
            for gl in (False, True):
                for N in (52, 53):
                    for readonly in (False, True):
                        rng = np.random.default_rng(37)
                        g = rng.integers(0, 3, size=(97, N), dtype=np.uint8)
                        if gl:
                            G = kernels.likelihoodData(calledToLikelihood(g, 0.05))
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
                            patch.object(
                                gpu, "_svdFrequencies", side_effect=AssertionError("cache")
                            ),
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
                            self.assertEqual((p.shape, q.shape), ((97, 3), (N, 3)))
                            assertValid(p, q)
                            self.assertTrue(np.isfinite(kernels.loglikeMissing(G, p, q)))

    def test_cli_keeps_subset_logs_and_checkpoints_separate(self):
        with cudaSession():
            rng = np.random.default_rng(784)
            M, N, K, m = 139, 53, 6, 67
            g = rng.integers(0, 3, (M, N), dtype=np.uint8)
            seen, sqp = [], gpu.sqpRun

            def fit(G, P, Q, nrm, y, run, L0=None, fixed=False, subset=False):
                res = sqp(G, P, Q, nrm, y, run, L0=L0, fixed=fixed, subset=subset)
                seen.append((P.shape[0], run.copy(), res, subset))
                return res

            with tempfile.TemporaryDirectory() as dr:
                root = Path(dr)
                prefix, output, ckpt = root / "panel", root / "fit", root / "fit.npz"
                writePlink(prefix, g)
                threads = os.environ.get("OMP_NUM_THREADS", "1")
                args = buildParser().parse_args(
                    [
                        "--bfile",
                        str(prefix),
                        "--K",
                        str(K),
                        "--gpu",
                        "--iter",
                        "3",
                        "--tole",
                        "0",
                        "--threads",
                        threads,
                        "--checkpoint",
                        str(ckpt),
                        "--out",
                        str(output),
                    ]
                )
                console = StringIO()
                with (
                    patch.object(defaults, "GPU_SVD_MIN_SAMPLES", 1),
                    patch.object(defaults, "INITIALIZATION_MARKERS", m),
                    patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
                    patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                    patch.object(gpu, "sqpRun", side_effect=fit),
                    patch.object(app, "saveCheckpoint", wraps=app.saveCheckpoint) as save,
                    redirect_stdout(console),
                ):
                    app.main(args)
                self.assertEqual([x[0] for x in seen], [m, M])
                self.assertEqual([x[3] for x in seen], [True, False])
                self.assertEqual(seen[0][2]["status"], "subset handoff")
                self.assertTrue(all(k not in seen[0][1] for k in ("save", "off", "log")))
                self.assertIn("save", seen[1][1])
                self.assertGreater(save.call_count, 0)
                for c in save.call_args_list:
                    self.assertEqual((c.args[1].shape, c.args[2].shape), ((M, K), (N, K)))
                    self.assertLessEqual(c.args[4], 3)
                p, q, like, it = app.loadCheckpoint(
                    ckpt, M, N, K, "unsupervised", 42, source=app.inputKey(args)
                )
                assertValid(p, q)
                self.assertEqual(it, seen[1][2]["iter"])
                np.testing.assert_allclose(
                    like, kernels.loglikeMissing(packGenotypes(g), p, q), atol=1e-7, rtol=1e-12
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

    def test_projection_matches_float64_reference_and_allele_flips(self):
        with cudaSession() as cp:
            for K, singular in (
                (2, False),
                (5, False),
                (9, False),
                (17, False),
                (32, False),
                (5, True),
            ):
                g, q, f, ref = makeProjectionFixture(K, singular)
                before = q.copy()
                tiles = gpu._svdTiles(cp, np, packGenotypes(g), f, K, 13 * 4 * g.shape[1])
                with self.subTest(K=K, singular=singular):
                    p = gpu._projectP(cp, np, utils, tiles, q)
                    self.assertEqual((tiles["chunk"], p.dtype), (13, np.float64))
                    np.testing.assert_allclose(p, ref, atol=3e-6, rtol=0)
                    np.testing.assert_array_equal(q, before)
                    assertValid(p, q)
                    flipped = gpu._svdTiles(
                        cp, np, packGenotypes(2 - g), 1.0 - f, K, 13 * 4 * g.shape[1]
                    )
                    np.testing.assert_allclose(
                        gpu._projectP(cp, np, utils, flipped, q), 1.0 - p, atol=3e-6, rtol=0
                    )

    def test_initializer_matches_explicit_seeded_subset_refinement(self):
        with cudaSession() as cp:
            cases = [(K, 139, 53, 67, 3) for K in (2, 3, 5, 9, 16, 32)]
            cases.extend(((128, 263, 137, 131, 1), (128, 263, 137, 131, 3)))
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
                    self.subTest(K=K, iter=it),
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
                    del ps, tiles
                    p, q = gpu.initializeUnsupervised(G, K, r1, run=run)
                    self.assertEqual(als.call_count, 2)
                    np.testing.assert_allclose(p, p0, atol=2e-6, rtol=0)
                    np.testing.assert_allclose(q, q0, atol=2e-6, rtol=0)
                    self.assertEqual(r0.bit_generator.state, r1.bit_generator.state)
                    self.assertEqual((p.dtype, q.dtype), (np.float64, np.float64))
                    assertValid(p, q)


### Check cached and streamed CUDA SVD paths
class SvdCacheTest(unittest.TestCase):
    def test_centering_and_frequency_kernels_are_shared_across_k(self):
        with cudaSession() as cp:
            for kind in ("packed", "likelihood"):
                G, _, _, _ = makeEmFixture(kind, 137, 53, 3)
                f = np.empty(137, np.float32)
                kernels.estimateFreq(G, f)
                ref = np.empty((137, 53), np.float32)
                utils._centeredChunk(G, ref, f, 0)
                previous = None
                for k in (3, 10, 32, 128):
                    T = gpu._svdTiles(cp, np, G, f, k, 6 << 10)
                    if previous is not None:
                        self.assertIs(T["center"], previous["center"])
                        self.assertIs(T["estimate"], previous["estimate"])
                    out = np.empty_like(ref)
                    for b, e, X in gpu._svdRows(T):
                        X.get(out=out[b:e])
                    np.testing.assert_allclose(out, ref, atol=3e-7, rtol=3e-7)
                    if kind == "likelihood":
                        np.testing.assert_allclose(gpu._svdFrequencies(T), f, atol=3e-6, rtol=0)
                    previous = T

    def test_single_population_cached_frequencies_skip_svd_storage(self):
        with cudaSession():
            rng = np.random.default_rng(955)
            G = kernels.likelihoodData(rng.dirichlet([0.4, 0.4, 0.4], (31, 257)).astype(np.float32))
            f = np.linspace(0.2, 0.8, 31, dtype=np.float32)
            for readonly in (False, True):
                f.setflags(write=not readonly)
                with (
                    self.subTest(readonly=readonly),
                    patch.object(gpu, "_svdTiles", side_effect=AssertionError("SVD allocated")),
                ):
                    p, q = gpu.initializeUnsupervised(
                        {**G, "freq": f}, 1, np.random.default_rng(956)
                    )
                np.testing.assert_array_equal(p[:, 0], f.astype(float))
                np.testing.assert_array_equal(q, np.ones((257, 1)))

    def test_batch_sketch_hit_projects_without_allocating_svd_tiles(self):
        with cudaSession() as cp:
            tiles = gpu._svdTiles
            for kind in ("packed", "likelihood"):
                with (
                    self.subTest(kind=kind),
                    patch.object(defaults, "INITIALIZATION_MARKERS", 97),
                    patch.object(defaults, "SVD_POWER_ITERATIONS", 2),
                    patch.object(defaults, "ALS_MAX_ITERATIONS", 2),
                    ExitStack() as stack,
                ):
                    G, _, _, _ = makeEmFixture(kind, 151, 259, 3)
                    run = {"seed": 955, "iter": 2, "quiet": True}
                    p, q = gpu.initializeUnsupervised(G, 5, np.random.default_rng(955), run=run)
                    run["init_cache"] = {"keep_panel": True}
                    gpu._cudaScope(cp, stack, 1)
                    gpu._cudaInput(G)
                    state = gpu._CUDA_SCOPE.get()
                    B = gpu._residentInput(cp, G)
                    state.update(input=B, device=cp.cuda.Device().id)
                    gpu.initializeUnsupervised(G, 4, np.random.default_rng(955), run=run)

                    def project(*args, project=False):
                        if not project:
                            raise cp.cuda.memory.OutOfMemoryError(1, 1, 1)
                        return tiles(*args, project=True)

                    with patch.object(gpu, "_svdTiles", side_effect=project) as alloc:
                        a, b = gpu.initializeUnsupervised(G, 5, np.random.default_rng(955), run=run)
                    alloc.assert_called_once()
                    self.assertIs(state["input"], B)
                    np.testing.assert_allclose(a, p, atol=2e-6, rtol=2e-6)
                    np.testing.assert_allclose(b, q, atol=2e-6, rtol=2e-6)

    def test_likelihood_initialization_saves_and_reuses_device_frequencies(self):
        with cudaSession():
            rng = np.random.default_rng(956)
            L = rng.dirichlet([0.4, 0.4, 0.4], (31, 257))
            scan, observed = gpu._svdFrequencies, []

            def frequencies(T):
                f = scan(T)
                observed.append(f.copy())
                return f

            with tempfile.TemporaryDirectory() as dr:
                source, cache = Path(dr) / "panel.beagle.gz", Path(dr) / "panel.gl.npy"
                writeBeagle(source, L)
                G, _, _, _, _ = utils.readBeagle(source, cache)
                key = utils._likelihoodCacheKey(cache)
                with patch.object(gpu, "_svdFrequencies", side_effect=frequencies):
                    p0, q0 = gpu.initializeUnsupervised(G, 3, np.random.default_rng(957))
                self.assertEqual(len(observed), 1)
                self.assertEqual(utils._likelihoodCacheKey(cache), key)
                loaded, _, _, _, reused = utils.readBeagle(source, cache)
                self.assertTrue(reused and "freq" in loaded)
                np.testing.assert_array_equal(loaded["freq"], observed[0])
                with patch.object(
                    gpu, "_svdFrequencies", side_effect=AssertionError("GL rescanned")
                ):
                    p1, q1 = gpu.initializeUnsupervised(loaded, 3, np.random.default_rng(957))
                np.testing.assert_allclose(p1, p0, atol=2e-6, rtol=2e-6)
                np.testing.assert_allclose(q1, q0, atol=2e-6, rtol=2e-6)

    def test_cached_and_packed_svd_match_streamed_tiles(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(957)
            g = rng.integers(0, 3, (137, 53), dtype=np.uint8)
            g[::7, ::5] = 9
            packed = packGenotypes(g)
            L = rng.uniform(0.01, 1.0, (137, 53, 3)).astype(np.float32)
            L /= L.sum(axis=2, keepdims=True)
            for G in (packed, kernels.likelihoodData(L, check=False)):
                f = np.empty(137, dtype=np.float32)
                kernels.estimateFreq(G, f)
                T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
                work = sum(T[x].nbytes for x in ("B", "X", "f"))
                for s in (None, np.arange(1, 137, 2, dtype=np.uint32)):
                    with patch.object(cp.cuda.runtime, "memGetInfo", return_value=(0, 8 << 30)):
                        ref = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(958))
                    out = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(958))
                    assertSvd(out, ref, atol=2e-5, rtol=2e-5)
                    if not kernels.isLikelihood(G):
                        M = 137 if s is None else s.size
                        budget = work + M * (G["data"].shape[1] + 4)
                        with (
                            patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", budget),
                            patch.object(gpu, "_svdRows", wraps=gpu._svdRows) as rows,
                        ):
                            out_p = gpu._randomSVD(cp, np, T, s, 3, 2, np.random.default_rng(958))
                        self.assertTrue(
                            all(isinstance(c.args[2], tuple) for c in rows.call_args_list)
                        )
                        assertSvd(out_p, ref, atol=2e-5, rtol=2e-5)

    def test_cache_obeys_workspace_and_device_reserve(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(959)
            G = packGenotypes(rng.integers(0, 3, (137, 53), dtype=np.uint8))
            f = np.empty(137, dtype=np.float32)
            kernels.estimateFreq(G, f)
            T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
            size = 4 * 137 * 53
            work = sum(T[x].nbytes for x in ("B", "X", "f"))
            packed = 137 * (G["data"].shape[1] + 4)
            cap = size + work
            reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, (8 << 30) // 10)
            cases = (
                (cap, 8 << 30, "centered"),
                (cap - 1, 8 << 30, "packed"),
                (packed + work, 8 << 30, "packed"),
                (packed + work - 1, 8 << 30, "packed"),
                (0, 8 << 30, "packed"),
                (cap, reserve + packed, "packed"),
                (cap, reserve + packed - 1, "streamed"),
                (cap, 0, "streamed"),
            )
            for budget, free, expected in cases:
                with (
                    self.subTest(budget=budget, free=free),
                    patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", budget),
                    patch.object(cp.cuda.runtime, "memGetInfo", return_value=(free, 8 << 30)),
                    patch.object(gpu, "_svdRows", wraps=gpu._svdRows) as rows,
                ):
                    gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(960))
                states = [c.args[2] if len(c.args) > 2 else None for c in rows.call_args_list]
                raw = sum(x is None for x in states)
                cached = [x for x in states if x is not None]
                self.assertEqual(raw, {"centered": 1, "packed": 0, "streamed": 3}[expected])
                self.assertEqual(len(cached), 0 if expected == "streamed" else 3)
                self.assertTrue(all(isinstance(x, tuple) == (expected == "packed") for x in cached))
                for x in cached:
                    nbytes = sum(v.nbytes for v in x) if isinstance(x, tuple) else x.nbytes
                    if not isinstance(x, tuple):
                        self.assertLessEqual(nbytes + work, budget)
                    self.assertLessEqual(nbytes + reserve, free)

    def test_svd_cache_allocation_failures_preserve_streamed_svd(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(961)
            G = packGenotypes(rng.integers(0, 3, (137, 53), dtype=np.uint8))
            f = np.empty(137, dtype=np.float32)
            kernels.estimateFreq(G, f)
            T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
            work = sum(T[x].nbytes for x in ("B", "X", "f"))
            cap = work + 137 * (G["data"].shape[1] + 4)
            with patch.object(cp.cuda.runtime, "memGetInfo", return_value=(0, 8 << 30)):
                ref = gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(962))
            empty = cp.empty
            for budget, target, expect_none in (
                (defaults.GPU_SVD_WORKSPACE_BYTES, (137, 53), False),
                (cap, (137, G["data"].shape[1]), True),
                (cap, 137, True),
            ):
                failed = []

                def allocate(shape, *args, **kwargs):
                    if shape == target:
                        failed.append(shape)
                        raise cp.cuda.memory.OutOfMemoryError(1, 0)
                    return empty(shape, *args, **kwargs)

                with (
                    self.subTest(target=target),
                    patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", budget),
                    patch.object(cp, "empty", side_effect=allocate),
                    patch.object(gpu, "_svdRows", wraps=gpu._svdRows) as rows,
                ):
                    out = gpu._randomSVD(cp, np, T, None, 3, 1, np.random.default_rng(962))
                self.assertEqual(len(failed), 1)
                if expect_none:
                    self.assertTrue(all(c.args[2] is None for c in rows.call_args_list))
                assertSvd(out, ref, atol=2e-5, rtol=2e-5)

    def test_likelihood_cache_reuses_selected_rows_within_device_reserve(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(967)
            L = rng.dirichlet([0.4, 0.4, 0.4], (137, 53)).astype(np.float32)
            L[::7, ::5] = np.float32(1 / 3)
            G = kernels.likelihoodData(L)
            f = np.empty(137, dtype=np.float32)
            kernels.estimateFreq(G, f)
            T = gpu._svdTiles(cp, np, G, f, 4, 6 << 10)
            s = np.arange(1, 137, 2, dtype=np.uint32)
            size = s.size * 53 * 4
            reserve = max(defaults.GPU_MEMORY_RESERVE_BYTES, (8 << 30) // 10)
            tiles = (s.size + T["chunk"] - 1) // T["chunk"]
            empty = cp.empty
            for free, fail in (
                (reserve + size - 1, False),
                (reserve + size, False),
                (8 << 30, True),
            ):

                def allocate(shape, *args, **kwargs):
                    if fail and shape == (s.size, 53):
                        raise cp.cuda.memory.OutOfMemoryError(size, 0)
                    return empty(shape, *args, **kwargs)

                with (
                    self.subTest(free=free, fail=fail),
                    patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", 1),
                    patch.object(cp.cuda.runtime, "memGetInfo", return_value=(free, 8 << 30)),
                    patch.object(cp, "empty", side_effect=allocate),
                    patch.object(gpu, "_svdCopy", wraps=gpu._svdCopy) as copies,
                ):
                    out = gpu._randomSVD(cp, np, T, s, 3, 1, np.random.default_rng(968))
                    cached = free >= reserve + size and not fail
                    self.assertEqual(copies.call_count, tiles * (1 if cached else 3))
                    if free < reserve + size:
                        ref = out
                    else:
                        assertSvd(out, ref, atol=2e-5, rtol=2e-5)

    def test_gpu_batch_k_first_order_reuses_per_seed_sketches(self):
        with cudaSession(), tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            src = root / "panel"
            G, _, _, _ = makeEmFixture("packed", 80, 259, 4)
            writePlink(src, _unpack(G))
            parser = buildParser()
            opts = [
                "--bfile",
                str(src),
                "--gpu",
                "--iter",
                "2",
                "--threads",
                os.environ.get("OMP_NUM_THREADS", "1"),
            ]
            console = StringIO()
            with (
                patch.object(defaults, "INITIALIZATION_MARKERS", 48),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 2),
                patch.object(defaults, "ALS_MAX_ITERATIONS", 2),
                patch.object(gpu, "_svdSketch", wraps=gpu._svdSketch) as sketch,
                redirect_stdout(console),
            ):
                app.main(
                    parser.parse_args(
                        opts
                        + ["--K", "2", "3", "4", "--seed", "1", "2", "3", "--out", str(root / "b")]
                    )
                )
            self.assertEqual(sketch.call_count, 3)
            text = console.getvalue()
            pos = -1
            for i, (k, s) in enumerate(((k, s) for k in (2, 3, 4) for s in (1, 2, 3)), 1):
                nxt = text.find(f"Fit {i}/9 | Unsupervised mode\nK={k}, seed={s},")
                self.assertGreater(nxt, pos)
                pos = nxt
            with (
                patch.object(defaults, "INITIALIZATION_MARKERS", 48),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 2),
                patch.object(defaults, "ALS_MAX_ITERATIONS", 2),
                redirect_stdout(StringIO()),
            ):
                app.main(
                    parser.parse_args(opts + ["--K", "4", "--seed", "2", "--out", str(root / "s")])
                )
            for ext in ("P", "Q"):
                np.testing.assert_allclose(
                    np.loadtxt(root / f"b.K4.s2.{ext}"),
                    np.loadtxt(root / f"s.K4.s2.{ext}"),
                    atol=1e-10,
                    rtol=0,
                )

    def test_fused_packed_projection_covers_all_bk_tiers_and_wide_fallback(self):
        with cudaSession() as cp:
            M, N = 71, 2051
            G, _, _, rng = makeEmFixture("packed", M, N, 5)
            B = G["data"]
            G = kernels.packedGenotypes(plink.packedFiles((B[:29], B[29:])), N, mapped=True)
            f = np.empty(M, np.float32)
            kernels.estimateFreq(G, f)
            X = np.empty((M, N), np.float32)
            utils._centeredChunk(G, X, f, 0)
            X64 = X.astype(np.float64)
            for K in (3, 8, 12, 16, 20, 24, 33, 64, 65):
                with self.subTest(K=K):
                    Q = rng.dirichlet(np.ones(K), N)
                    V = rng.standard_normal((N, K), dtype=np.float32) / np.sqrt(np.float32(N))
                    S = np.arange(1, K + 1, dtype=np.float32)
                    T = gpu._svdTiles(cp, np, G, f, K, 16 << 20, project=True)
                    ref_p = utils._projectP(G, f, Q)
                    ref_u = X64 @ (V / S)
                    if K <= gpu._FUSED_MAX_K:
                        self.assertIsNone(T["X"])
                        with patch.object(gpu, "_svdCenter", side_effect=AssertionError("Decoded")):
                            p = gpu._projectP(cp, np, utils, {**T, "mapped": False}, Q)
                            u = gpu._projectSVD(cp, np, T, S, V)
                    else:
                        self.assertIsNotNone(T["X"])
                        p = gpu._projectP(cp, np, utils, {**T, "mapped": False}, Q)
                        u = gpu._projectSVD(cp, np, T, S, V)
                    np.testing.assert_allclose(p, ref_p, atol=3e-6, rtol=0)
                    np.testing.assert_allclose(u, ref_u, atol=3e-6, rtol=0)

            # Split-N scratch OOM cleanly falls back to split_n=1 without error
            T = gpu._svdTiles(cp, np, G, f, 12, 16 << 20, project=True)
            Q = rng.dirichlet(np.ones(12), N)
            ref_p = utils._projectP(G, f, Q)
            empty = cp.empty

            def failSplit(shape, *args, **kwargs):
                if isinstance(shape, int) and shape > M * 12:
                    raise cp.cuda.memory.OutOfMemoryError(1, 0)
                return empty(shape, *args, **kwargs)

            with patch.object(cp, "empty", side_effect=failSplit):
                p_oom = gpu._projectP(cp, np, utils, {**T, "mapped": False}, Q)
            np.testing.assert_allclose(p_oom, ref_p, atol=3e-6, rtol=0)

    def test_fused_packed_svd_matches_decoded_reference_across_cache_modes(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(981)
            M, N, K_true = 317, 513, 6
            P_t = rng.uniform(0.1, 0.9, (M, K_true))
            Q_t = rng.dirichlet(np.full(K_true, 0.1), N)
            g = rng.binomial(2, P_t @ Q_t.T).astype(np.uint8)
            g[::11, ::7] = 9
            G = packGenotypes(g)
            f = np.empty(M, dtype=np.float32)
            kernels.estimateFreq(G, f)
            sub = np.arange(1, M, 2, dtype=np.uint32)

            for K, s in ((5, None), (5, sub), (12, None)):
                with self.subTest(K=K, subset=s is not None):
                    T_ref = gpu._svdTiles(cp, np, G, f, K, 16 << 20)
                    with patch.object(gpu, "_FUSED_MAX_K", 0):
                        ref = gpu._randomSVD(cp, np, T_ref, s, K, 2, np.random.default_rng(982))

                    # Cached packed fused path avoids dense X allocation and _svdCenter
                    T = gpu._svdTiles(cp, np, G, f, K, 16 << 20)
                    self.assertIsNone(T["X"])
                    with patch.object(gpu, "_svdCenter", side_effect=AssertionError("Decoded")):
                        out_cached = gpu._randomSVD(cp, np, T, s, K, 2, np.random.default_rng(982))
                    assertSvd(out_cached, ref, atol=3e-5, rtol=3e-5)

                    # Streamed fused path (no device cache) matches decoded reference
                    T_sm = gpu._svdTiles(cp, np, G, f, K, 64 * 4 * N)
                    self.assertIsNone(T_sm["X"])
                    with (
                        patch.object(cp.cuda.runtime, "memGetInfo", return_value=(0, 8 << 30)),
                        patch.object(gpu, "_svdCenter", side_effect=AssertionError("Decoded")),
                    ):
                        out_stream = gpu._randomSVD(
                            cp, np, T_sm, s, K, 2, np.random.default_rng(982)
                        )
                    assertSvd(out_stream, ref, atol=3e-5, rtol=3e-5)

                    # Resident input path (and subset compaction) matches decoded reference
                    with ExitStack() as stack:
                        gpu._cudaScope(cp, stack, 1)
                        gpu._cudaInput(G)
                        state = gpu._CUDA_SCOPE.get()
                        state.update(input=cp.asarray(G["data"]), device=cp.cuda.Device().id)
                        with patch.object(gpu, "_svdCenter", side_effect=AssertionError("Decoded")):
                            out_res = gpu._randomSVD(cp, np, T, s, K, 2, np.random.default_rng(982))
                        assertSvd(out_res, ref, atol=3e-5, rtol=3e-5)

    def test_gpu_eig_svd_preserves_fp64_gram_precision_on_ill_conditioned_fp32(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(985)
            Q1, _ = np.linalg.qr(rng.standard_normal((1024, 8)))
            Q2, _ = np.linalg.qr(rng.standard_normal((8, 8)))
            S_true = np.geomspace(1.0, 1e-4, 8)
            X = np.ascontiguousarray((Q1 * S_true) @ Q2.T, dtype=np.float32)
            with patch.object(cp.linalg, "svd", side_effect=AssertionError("Fell back to SVD")):
                U, S, V = gpu._eigSVD(cp, cp.asarray(X), 8)
            self.assertEqual((U.dtype, S.dtype, V.dtype), (cp.float32, cp.float32, cp.float32))
            np.testing.assert_allclose(S.get(), S_true, atol=2e-6, rtol=5e-4)
            np.testing.assert_allclose(U.get().T @ U.get(), np.eye(8), atol=2e-4, rtol=0)
            np.testing.assert_allclose(V.get().T @ V.get(), np.eye(8), atol=1e-5, rtol=0)

            # Rank-deficient matrices fall back from Gram eigh to exact SVD and raise when K > rank
            for dtype in (np.float32, np.float64):
                C = np.ascontiguousarray(
                    rng.standard_normal((200, 2)) @ rng.standard_normal((2, 10)), dtype=dtype
                )
                Cd = cp.asarray(C)
                with self.assertRaisesRegex(ValueError, "rank deficient"):
                    gpu._eigSVD(cp, Cd, 5)
                U2, S2, V2 = gpu._eigSVD(cp, Cd)
                np.testing.assert_allclose(U2.get().T @ U2.get(), np.eye(10), atol=1e-4, rtol=0)
                np.testing.assert_allclose(V2.get().T @ V2.get(), np.eye(10), atol=1e-4, rtol=0)
            bad = cp.asarray(X, dtype=cp.float64)
            bad[0, 0] = cp.nan
            with self.assertRaises((ValueError, np.linalg.LinAlgError)):
                gpu._eigSVD(cp, bad, 2)


if __name__ == "__main__":
    unittest.main()
