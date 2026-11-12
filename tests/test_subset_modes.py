"""Check shared subset initialization with missing calls and likelihoods."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from helpers import (
    _unpack,
    assertValid,
    loadCupy,
    makeEmFixture,
    packGenotypes,
    sharedAls,
    sharedCenter,
)

from fastmixture2 import defaults, functions, gpu, kernels, shared, utils


### Compare real kernels with the explicit subset and projection sequence
def checkPipeline(test, device, N, M=139, mapped=False, streamed=False, seed=None):
    K, m = 3, 50
    init = gpu.initializeUnsupervised if device else utils.initializeUnsupervised
    module = gpu if device else functions
    for kind in ("packed", "likelihood"):
        fit = module.likelihoodRun if kind == "likelihood" else module.sqpRun
        G, _, _, _ = makeEmFixture(kind, M, N, K)
        f = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(G, f, empty=-1.0)
        G["freq"] = f
        G["data"].setflags(write=False)
        draw = 419 if seed is None else seed
        s = utils.initializationMarkers(M, m, np.random.default_rng(draw), seed)
        X = (
            kernels.likelihoodData(G["data"][s], check=False)
            if kind == "likelihood"
            else kernels.packedGenotypes(G["data"][s], N)
        )
        X["freq"] = f[s].copy()
        nrm = np.full(N, 2.0 * m)
        if kind == "packed":
            shared.countPackedRows(X["data"], nrm, N)
        run = {"iter": 2, "tole": 0, "check": 1, "quiet": True, "gpu": device}
        if seed is not None:
            run["seed"] = seed
        r0, r1 = np.random.default_rng(draw), np.random.default_rng(draw)
        limit = m * G["data"][0].nbytes - 1 if mapped else defaults.SVD_WORKSPACE_BYTES
        subset = utils._subsetData

        def data(*args, **kwargs):
            out = subset(*args, **kwargs)
            test.assertEqual(kernels.isMemoryMapped(out), mapped)
            return out

        select = gpu._selectBackend
        seen = []

        def backend(cp, np, G, P, Q, run, gl=False, fixed=False, y=None):
            if not streamed:
                return select(cp, np, G, P, Q, run, gl=gl, fixed=fixed, y=y)
            fit = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
            D = fit(cp, np, G, P, Q, max_bytes=17 * G["data"][0].nbytes, exact=True)
            test.assertEqual(D["chunk"], 17)
            seen.append(G["mapped"])
            return gpu._prepareOptimizer(D, y, fixed)

        with (
            test.subTest(device=device, N=N, kind=kind),
            patch.object(defaults, "INITIALIZATION_MARKERS", m),
            patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
            patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
            patch.object(defaults, "SVD_WORKSPACE_BYTES", limit),
            patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", limit),
            patch.object(utils, "_centeredChunk", new=sharedCenter(X)),
            patch.object(utils, "factorALS", side_effect=sharedAls()) as factor_run,
            patch.object(utils, "_subsetData", side_effect=data) as copy,
            patch.object(gpu, "_selectBackend", side_effect=backend),
        ):
            ps, q0 = init(X, K, r0)
            fit(X, ps, q0, nrm, None, run.copy(), subset=True)
            before = q0.copy()
            if device:
                cp = loadCupy()
                T = gpu._svdTiles(cp, np, G, f, K, defaults.GPU_SVD_WORKSPACE_BYTES)
                p0 = gpu._projectP(cp, np, utils, T, q0)
                del T
            else:
                p0 = utils._projectP(G, f, q0)
            np.testing.assert_array_equal(q0, before)
            p0[s] = ps
            p, q = init(G, K, r1, run=run)
            test.assertEqual(factor_run.call_count, 2)
            test.assertEqual(copy.call_count, 1)
            test.assertEqual(run["init"]["markers"], m)
            test.assertEqual(run["init"]["iter"], 2)
            test.assertEqual(r0.bit_generator.state, r1.bit_generator.state)
            np.testing.assert_allclose(p, p0, atol=3e-6, rtol=0)
            np.testing.assert_allclose(q, q0, atol=3e-6, rtol=0)
            assertValid(p, q)
            test.assertTrue(np.isfinite(kernels.loglike(G, p, q)))
            if streamed:
                test.assertEqual(seen, [False, True])


### Refine full small panels once without subset copies or projection
def checkFull(test, device, N):
    m, K = 50, 3
    init = gpu.initializeUnsupervised if device else utils.initializeUnsupervised
    module = gpu if device else functions
    for kind in ("packed", "likelihood"):
        name = "likelihoodRun" if kind == "likelihood" else "sqpRun"
        fit = getattr(module, name)
        for M in (m - 1, m):
            G, _, _, _ = makeEmFixture(kind, M, N, K)
            nrm = np.full(N, 2.0 * M)
            if kind == "packed":
                shared.countPackedRows(G["data"], nrm, N)
            run = {"iter": 2, "tole": 0, "check": 1, "quiet": True, "gpu": device}
            with (
                test.subTest(kind=kind, M=M, N=N),
                patch.object(defaults, "INITIALIZATION_MARKERS", m),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
                patch.object(utils, "_subsetData", side_effect=AssertionError("Subset copy")),
                patch.object(utils, "_projectP", side_effect=AssertionError("CPU projection")),
                patch.object(gpu, "_projectP", side_effect=AssertionError("GPU projection")),
                patch.object(module, name, wraps=fit) as refine,
            ):
                p, q = init(G, K, np.random.default_rng(421), run=run)
                refine.assert_not_called()
                test.assertNotIn("init", run)
                functions.hybridRun(G, p, q, nrm, None, run)
                test.assertEqual(refine.call_count, 1)
                test.assertEqual(refine.call_args.args[0]["data"].shape, G["data"].shape)
                assertValid(p, q)


### Keep storage changes independent of numerical precision and RNG draws
def checkStorage(test, device, N):
    init = gpu.initializeUnsupervised if device else utils.initializeUnsupervised
    subset = utils._subsetData
    for kind in ("packed", "likelihood"):
        for K in (3, 5):
            M, m = 73, 50
            G, _, _, _ = makeEmFixture(kind, M, N, K)
            f = np.empty(M, dtype=np.float32)
            kernels.estimateFreq(G, f, empty=-1.0)
            G["freq"] = f
            G["data"].flags.writeable = f.flags.writeable = False
            results = []
            for mapped in (False, True):

                def storage(G, s, limit, order=None, run=None):
                    limit = 3 * G["data"][0].nbytes if mapped else G["data"].nbytes
                    X = subset(G, s, limit, order=order, run=run)
                    test.assertEqual(X["mapped"], mapped)
                    return X

                rng = np.random.default_rng(423)
                run = {"iter": 4, "tole": 0, "check": 1, "quiet": True}
                with (
                    test.subTest(kind=kind, K=K, N=N, mapped=mapped),
                    patch.object(defaults, "INITIALIZATION_MARKERS", m),
                    patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                    patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
                    patch.object(utils, "_subsetData", new=storage),
                ):
                    p, q = init(G, K, rng, run=run)
                res = {
                    key: run["init"][key] for key in ("like", "iter", "conv", "status", "markers")
                }
                results.append((p, q, rng.bit_generator.state, res))
            test.assertEqual(results[0][2:], results[1][2:])
            for a, b in zip(results[0][:2], results[1][:2], strict=True):
                test.assertEqual(a.tobytes(), b.tobytes())


### Hand tied GL subset proposals to the full fit without EM rescue
def checkHandoff(test, device):
    module = gpu if device else functions
    name = "_sqpProposal" if device else "_likelihoodSqpCandidate"
    em = "_emProposal" if device else "_emCandidate"
    proposal = getattr(module, name)
    for fixed in (False, True):
        for n in (2, 5):
            G, p, q, _ = makeEmFixture("likelihood", 139, 53, 5)
            raw, p0, q0 = G["data"].copy(), p.copy(), q.copy()

            def step(*args, **kw):
                proposal(*args, **kw)
                return args[9], False

            opt = {"iter": n, "tole": 1e-10, "check": 100, "quiet": True}
            before = opt.copy()
            with (
                test.subTest(device=device, fixed=fixed, iterations=n),
                patch.object(module, name, side_effect=step) as calls,
                patch.object(module, em, side_effect=AssertionError("Subset EM/QN")),
            ):
                res = module.likelihoodRun(
                    G, p, q, np.full(53, 278.0), None, opt, fixed=fixed, subset=True
                )
            test.assertEqual(res["status"], "subset handoff")
            test.assertEqual(res["iter"], 1)
            test.assertFalse(res["conv"])
            calls.assert_called_once()
            test.assertEqual(opt, before)
            np.testing.assert_array_equal(p, p0)
            np.testing.assert_array_equal(q, q0)
            np.testing.assert_array_equal(G["data"], raw)
            np.testing.assert_allclose(res["like"], kernels.loglike(G, p, q), atol=1e-7, rtol=2e-13)


### Check bounded copying, row order and temporary-file cleanup
class SubsetStorageTest(unittest.TestCase):
    def test_gathered_and_reordered_tiles_expire_before_the_next_copy(self):
        s = np.arange(2, 63, dtype=np.uint32)
        for kind in ("packed", "likelihood"):
            G, _, _, rng = makeEmFixture(kind, 73, 21, 3)
            for order in (None, rng.permutation(21)):
                refs = []

                class Rows(np.ndarray):
                    def __getitem__(self, key):
                        if isinstance(key, np.ndarray):
                            if any(ref() is not None for ref in refs):
                                raise AssertionError("Previous subset tile is still retained")
                            out = super().__getitem__(key)
                            refs.append(weakref.ref(out))
                            return out
                        return super().__getitem__(key)

                full, contiguous = np.full, np.ascontiguousarray

                def alloc(*args, **kw):
                    out = full(*args, **kw)
                    refs.append(weakref.ref(out))
                    return out

                def layout(*args, **kw):
                    out = contiguous(*args, **kw)
                    refs.append(weakref.ref(out))
                    return out

                expected = G["data"][s]
                if order is not None:
                    expected = (
                        expected[:, order]
                        if kind == "likelihood"
                        else packGenotypes(_unpack(G)[s][:, order])["data"]
                    )
                X = {**G, "data": G["data"].view(Rows)}
                X["data"].flags.writeable = False
                with (
                    self.subTest(kind=kind, ordered=order is not None),
                    patch.object(np, "full", new=alloc),
                    patch.object(np, "ascontiguousarray", new=layout),
                ):
                    sub = utils._subsetData(X, s, 24 * G["data"][0].nbytes, order=order)
                    self.assertTrue(sub["mapped"])
                    self.assertTrue(all(ref() is None for ref in refs))
                    self.assertEqual(sub["data"].tobytes(), expected.tobytes())

    def test_mapped_and_memory_subsets_match_bytes_with_bounded_gathers(self):
        s = np.array([26, 1, 13, 7, 19, 2, 30], dtype=np.uint32)
        for kind in ("packed", "likelihood"):
            G, _, _, _ = makeEmFixture(kind, 43, 21, 3)
            original = G["data"].copy()
            row = G["data"][0].nbytes
            expected = G["data"][s].copy()
            for limit in (len(s) * row, 3 * row, row - 1):
                seen, files = [], []
                mapped = limit < expected.nbytes
                rows = max(1, min(defaults.SVD_CHUNK_MARKERS, limit // row))

                class Rows(np.ndarray):
                    def __getitem__(self, key):
                        if isinstance(key, np.ndarray):
                            seen.append(key.size)
                            if mapped and key.size > rows:
                                raise AssertionError("Unbounded subset copy")
                        return super().__getitem__(key)

                X = {**G, "data": G["data"].view(Rows)}
                X["data"].flags.writeable = False
                temporary = tempfile.TemporaryFile
                with tempfile.TemporaryDirectory() as dr:

                    def out(*args, **kw):
                        kw["dir"] = dr
                        f = temporary(*args, **kw)
                        files.append(f)
                        return f

                    with (
                        self.subTest(kind=kind, limit=limit),
                        patch.object(utils.tempfile, "TemporaryFile", side_effect=out),
                    ):
                        sub = utils._subsetData(X, s, limit)
                    self.assertEqual(sub["mapped"], mapped)
                    self.assertEqual(sub["data"].flags.writeable, not mapped)
                    self.assertTrue(sub["data"].flags.c_contiguous)
                    self.assertEqual(sub["samples"], G["samples"])
                    self.assertEqual(sub["data"].dtype, expected.dtype)
                    self.assertEqual(sub["data"].tobytes(), expected.tobytes())
                    self.assertFalse(np.shares_memory(sub["data"], G["data"]))
                    self.assertEqual(len(files), int(mapped))
                    self.assertTrue(all(f.closed for f in files))
                    self.assertEqual(list(Path(dr).iterdir()), [])
                    if mapped:
                        self.assertEqual(sum(seen), len(s))
                        base = sub["data"]
                        while not isinstance(base, np.memmap):
                            base = base.base
                        ref = weakref.ref(base)
                        self.assertFalse(base._mmap.closed)
                        del base, sub
                        self.assertIsNone(ref())
                np.testing.assert_array_equal(G["data"], original)

    def test_copy_and_optimizer_errors_release_temporary_storage(self):
        G, p, q, _ = makeEmFixture("packed", 139, 53, 3)
        s = np.arange(50, dtype=np.uint32)
        row = G["data"][0].nbytes
        for error in ("copy", "fit"):
            seen, files, refs = [], [], []

            class Rows(np.ndarray):
                def __getitem__(self, key):
                    if isinstance(key, np.ndarray):
                        seen.append(key.size)
                        if error == "copy" and len(seen) == 2:
                            raise OSError("subset copy failed")
                    return super().__getitem__(key)

            def fit(X, *_args):
                self.assertTrue(X["mapped"])
                refs.append(weakref.ref(X["data"]))
                raise OSError("subset fit failed")

            X = {**G, "data": G["data"].view(Rows)}
            temporary = tempfile.TemporaryFile
            with tempfile.TemporaryDirectory() as dr:

                def out(*args, **kw):
                    kw["dir"] = dr
                    f = temporary(*args, **kw)
                    files.append(f)
                    return f

                with (
                    self.subTest(error=error),
                    patch.object(utils.tempfile, "TemporaryFile", side_effect=out),
                    self.assertRaisesRegex(OSError, f"subset {error} failed"),
                ):
                    utils._refineSubset(X, p[:50], q, s, {}, fit, 3 * row)
                self.assertTrue(files[0].closed)
                self.assertEqual(list(Path(dr).iterdir()), [])
                self.assertTrue(all(ref() is None for ref in refs))


### Check CPU projection arithmetic, subset counts and actual GL refinement
class SubsetModesTest(unittest.TestCase):
    def test_likelihood_subset_handoff_skips_em_like_called_genotypes(self):
        checkHandoff(self, False)

    def test_explicit_seed_preserves_svd_and_als_draws(self):
        checkPipeline(self, False, 53, seed=42)

    def test_missing_calls_and_likelihoods_follow_the_shared_pipeline(self):
        checkPipeline(self, False, 53)

    def test_intermediate_and_mapped_panels_follow_the_shared_pipeline(self):
        for M, mapped in ((51, False), (99, False), (73, True)):
            checkPipeline(self, False, 53, M=M, mapped=mapped)

    def test_pipeline_tolerates_float32_centering_roundoff(self):
        center = utils._centeredChunk

        def decode(G, X, f, b, s=None):
            center(G, X, f, b, s)
            if kernels.isLikelihood(G) and s is not None:
                np.nextafter(X, np.float32(direction), out=X)

        for mapped in (False, True):
            for direction in (-np.inf, np.inf):
                with (
                    self.subTest(mapped=mapped, direction=direction),
                    patch.object(utils, "_centeredChunk", side_effect=decode),
                ):
                    checkPipeline(self, False, 53, M=73, mapped=mapped)

    def test_full_small_panels_refine_once(self):
        checkFull(self, False, 53)

    def test_storage_preserves_seeded_refinement(self):
        checkStorage(self, False, 53)

    def test_likelihood_projection_is_bounded_and_preserves_q(self):
        G, _, q, _ = makeEmFixture("likelihood", 139, 53, 3)
        f = np.empty(139, dtype=np.float32)
        kernels.estimateFreq(G, f, empty=-1.0)
        h = f.astype(float)[:, None]
        x = G["data"].astype(float)
        w = x * np.stack(np.broadcast_arrays((1 - h) ** 2, 2 * h * (1 - h), h * h), axis=2)
        x = (w[..., 1] + 2 * w[..., 2]) / w.sum(axis=2) - 2 * h
        ref = np.clip(h + 0.5 * x @ np.linalg.pinv(q).T, 1e-5, 1 - 1e-5)
        before = q.copy()
        with patch.object(defaults, "SVD_WORKSPACE_BYTES", 13 * 12 * 53):
            p = utils._projectP(G, f, q)
        np.testing.assert_allclose(p, ref, atol=3e-6, rtol=0)
        np.testing.assert_array_equal(q, before)
        assertValid(p, q)

    def test_unobserved_subset_samples_do_not_reach_the_optimizer(self):
        G, p, q, _ = makeEmFixture("packed", 139, 53, 3)
        G["data"][:, 0] = np.uint8(0x55)
        fit = Mock(side_effect=AssertionError("Unobserved subset sample"))
        run = {}
        utils._refineSubset(G, p[:50], q, np.arange(50), run, fit)
        fit.assert_not_called()
        self.assertNotIn("init", run)


### Check CUDA refinement with CPU fallback and device SVD
class SubsetModesCudaTest(unittest.TestCase):
    def test_likelihood_subset_handoff_skips_em_like_called_genotypes(self):
        cp = loadCupy()
        try:
            checkHandoff(self, True)
        finally:
            gpu._releaseCuda(cp)

    def test_explicit_seed_preserves_draws_with_both_svd_backends(self):
        cp = loadCupy()
        try:
            for N in (53, 269):
                checkPipeline(self, True, N, seed=42)
        finally:
            gpu._releaseCuda(cp)

    def test_both_svd_backends_share_missing_and_likelihood_refinement(self):
        cp = loadCupy()
        try:
            for N in (53, 269):
                checkPipeline(self, True, N)
        finally:
            gpu._releaseCuda(cp)

    def test_mapped_intermediate_panels_work_with_both_svd_backends(self):
        cp = loadCupy()
        try:
            for N in (53, 269):
                checkPipeline(self, True, N, M=73, mapped=True)
        finally:
            gpu._releaseCuda(cp)

    def test_mapped_subsets_stream_with_async_tile_tails(self):
        cp = loadCupy()
        try:
            with patch.object(gpu, "_prepareAsyncTiles", wraps=gpu._prepareAsyncTiles) as prefetch:
                checkPipeline(self, True, 269, M=73, mapped=True, streamed=True)
            self.assertEqual(prefetch.call_count, 2)
        finally:
            gpu._releaseCuda(cp)

    def test_full_small_panels_refine_once_with_both_svd_backends(self):
        cp = loadCupy()
        try:
            for N in (53, 269):
                checkFull(self, True, N)
        finally:
            gpu._releaseCuda(cp)

    def test_storage_preserves_seeded_refinement_with_both_svd_backends(self):
        cp = loadCupy()
        try:
            for N in (53, 269):
                checkStorage(self, True, N)
        finally:
            gpu._releaseCuda(cp)
