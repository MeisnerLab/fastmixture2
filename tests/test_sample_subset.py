"""Check bounded sample splitting and CPU/CUDA subset projection."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
import weakref
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from helpers import (
    _unpack,
    assertValid,
    loadCupy,
    makeEmFixture,
    makeLikelihoodFixture,
    packGenotypes,
    sharedAls,
    sharedCenter,
)

from fastmixture2 import defaults, functions, gpu, kernels, plink, shared, utils


### Compare the initializer with independently selected sample panels
def checkCap(test, device, N, streamed=False, kind="packed", n=31, G=None):
    gl = kind == "likelihood"
    M, m, K, seed = 139, 50, 5, 42
    draw = np.random.default_rng([seed, N, 0x53414D50, 0])
    idx = np.sort(draw.choice(N, n, replace=False))
    rest = np.setdiff1d(np.arange(N), idx)
    if G is None:
        G, _, _, _ = makeEmFixture(kind, M, N, K)
    if gl:
        G["data"][:, [idx[0], rest[0]]] = np.float32(1 / 3)
    g = G["data"] if gl else _unpack(G)
    G["data"].flags.writeable = False
    f = np.empty(M, np.float32)
    kernels.estimateFreq(G, f)
    G["freq"] = f
    s = utils.initializationMarkers(M, m, np.random.default_rng(seed), seed=seed)
    wrap = partial(kernels.likelihoodData, check=False) if gl else packGenotypes
    X = wrap(g[s])
    X["freq"] = f[s].copy()
    module = gpu if device else functions
    init = gpu.initializeUnsupervised if device else utils.initializeUnsupervised
    name = "likelihoodRun" if gl else "sqpRun"
    fit = getattr(module, name)
    run = {"seed": seed, "iter": 3, "tole": 0, "quiet": True, "check": 1, "gpu": device}
    cap = 3 * (12 * N if gl else (n + 3) // 4 + (N - n + 3) // 4)
    seen = []
    select = gpu._selectBackend

    def backend(cp, np, G, P, Q, run, gl=False, fixed=False, y=None):
        if not streamed:
            return select(cp, np, G, P, Q, run, gl=gl, fixed=fixed, y=y)
        stream = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
        D = stream(
            cp, np, G, P, Q, max_bytes=7 * G["data"][0].nbytes, exact=True, mixed=True, fixed=fixed
        )
        test.assertEqual(D["chunk"], 7)
        return gpu._prepareOptimizer(D, y, fixed)

    def tracked(X, P, Q, nrm, y, opt, fixed=False, subset=False):
        test.assertTrue(subset)
        test.assertNotIn("save", opt)
        test.assertNotIn("off", opt)
        test.assertNotIn("seed", opt)
        test.assertIsNone(y)
        if fixed:
            test.assertIsNone(seen[0][2]())
        expected = np.full(len(Q), 2.0 * m) if gl else 2.0 * (_unpack(X) != 9).sum(axis=0)
        np.testing.assert_array_equal(nrm, expected)
        before = P.copy()
        res = fit(X, P, Q, nrm, y, opt, fixed=fixed, subset=subset)
        if fixed:
            np.testing.assert_array_equal(P, before)
        seen.append((len(Q), fixed, weakref.ref(X["data"])))
        return res

    with (
        patch.object(defaults, "INITIALIZATION_MARKERS", m),
        patch.object(defaults, "INITIALIZATION_SAMPLES", n),
        patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
        patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
        patch.object(defaults, "SVD_WORKSPACE_BYTES", cap),
        patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", cap),
        patch.object(utils, "_centeredChunk", new=sharedCenter(X)),
        patch.object(utils, "factorALS", side_effect=sharedAls()),
        patch.object(gpu, "_selectBackend", new=backend),
    ):
        p0, q0 = init(X, K, np.random.default_rng(seed))
        empty = q0[[idx[0], rest[0]]].copy() if gl else None
        for take, fixed in ((idx, False), (rest, True)):
            sub = wrap(np.ascontiguousarray(g[s][:, take]))
            q = np.ascontiguousarray(q0[take])
            nrm = np.full(len(take), 2.0 * m) if gl else 2.0 * (g[s][:, take] != 9).sum(axis=0)
            fit(sub, p0, q, nrm, None, run.copy(), fixed=fixed, subset=True)
            q0[take] = q
        exact = kernels.loglikeMissing(wrap(g[s]), p0, q0)
        ps = p0
        p0 = gpu.projectP(G, f, q0) if device else utils._projectP(G, f, q0)
        p0[s] = ps
        messages = []
        run.update(
            log=messages.append, save=Mock(side_effect=AssertionError("Saved subset")), off=9
        )
        with (
            patch.object(module, name, new=tracked),
            patch.object(utils, "_subsetData", side_effect=AssertionError("Intermediate subset")),
        ):
            p, q = init(G, K, np.random.default_rng(seed), run=run)
    test.assertEqual([(x[0], x[1]) for x in seen], [(n, False), (N - n, True)])
    test.assertTrue(all(ref() is None for _, _, ref in seen))
    test.assertEqual(run["init"]["samples"], n)
    test.assertEqual(run["init"]["markers"], m)
    test.assertIn("projection", run["init"])
    np.testing.assert_allclose(run["init"]["like"], exact, atol=1e-7, rtol=2e-13)
    np.testing.assert_allclose(p, p0, atol=3e-6 if device else 1e-12, rtol=0)
    np.testing.assert_allclose(q, q0, atol=3e-6 if device else 1e-12, rtol=0)
    if gl:
        np.testing.assert_allclose(q[[idx[0], rest[0]]], empty, atol=2e-12, rtol=0)
    test.assertIn(f"{n}/{N} joint samples", messages[-1])
    test.assertIn("Q iterations", messages[-1])
    assertValid(p, q)


### Preserve input values and bound both output buffers
class SampleStorageTest(unittest.TestCase):
    def test_likelihood_samples_match_reference_in_memory_and_mapped(self):
        for N in (87, 65_539):
            G, _, _, rng = makeEmFixture("likelihood", 7, N, 3)
            L = G["data"]
            L[:, 0] = np.float32(1 / 3)
            L.flags.writeable = False
            s = np.array([6, 1, 4, 0], np.uint32)
            for n in (1, 31, N - 1):
                idx = np.sort(rng.choice(N, n, replace=False)).astype(np.uint32)
                rest = np.setdiff1d(np.arange(N, dtype=np.uint32), idx)
                row = 12 * N
                for limit in (row, len(s) * row):
                    with self.subTest(N=N, n=n, limit=limit):
                        A, C = utils._sampleData(G, s, idx, rest, limit)
                        np.testing.assert_array_equal(A["data"], L[s][:, idx])
                        np.testing.assert_array_equal(C["data"], L[s][:, rest])
                        self.assertTrue(kernels.isLikelihood(A) and kernels.isLikelihood(C))
                        self.assertEqual(A["mapped"], limit < len(s) * row)
                        self.assertEqual(C["mapped"], A["mapped"])
                        self.assertEqual(A["data"].flags.writeable, not A["mapped"])
                        self.assertEqual(C["data"].flags.writeable, not C["mapped"])

    def test_all_codes_tails_and_partitioned_rows_match_reference(self):
        rng = np.random.default_rng(791)
        B = np.tile(np.arange(256, dtype=np.uint8), (7, 1))
        B.flags.writeable = False
        for N in (1021, 1022, 1023, 1024):
            G = kernels.packedGenotypes(B, N)
            g = _unpack(G)
            s = np.array([6, 1, 4, 0], np.uint32)
            for n in (1, 31, N - 1):
                idx = np.sort(rng.choice(N, n, replace=False)).astype(np.uint32)
                rest = np.setdiff1d(np.arange(N, dtype=np.uint32), idx)
                row = (n + 3) // 4 + (N - n + 3) // 4
                for parts in (False, True):
                    X = (
                        kernels.packedGenotypes(plink.packedFiles([B[:2], B[2:5], B[5:]]), N)
                        if parts
                        else G
                    )
                    for limit in (row, len(s) * row):
                        with self.subTest(N=N, n=n, parts=parts, limit=limit):
                            A, C = utils._sampleData(X, s, idx, rest, limit)
                            np.testing.assert_array_equal(
                                A["data"], packGenotypes(g[s][:, idx])["data"]
                            )
                            np.testing.assert_array_equal(
                                C["data"], packGenotypes(g[s][:, rest])["data"]
                            )
                            self.assertEqual(A["mapped"], limit < len(s) * row)
                            self.assertEqual(C["mapped"], A["mapped"])

    def test_sample_indices_above_uint16_match_reference(self):
        rng = np.random.default_rng(792)
        for N in (65_539, 252_007):
            g = rng.choice(np.array([0, 1, 2, 9], np.uint8), (3, N))
            G = packGenotypes(g)
            idx = np.sort(rng.choice(N, 50_000, replace=False)).astype(np.uint32)
            rest = np.setdiff1d(np.arange(N, dtype=np.uint32), idx)
            A, C = utils._sampleData(G, np.array([2, 0], np.uint32), idx, rest, 16 << 20)
            np.testing.assert_array_equal(A["data"], packGenotypes(g[[2, 0]][:, idx])["data"])
            np.testing.assert_array_equal(C["data"], packGenotypes(g[[2, 0]][:, rest])["data"])

    def test_copy_budget_and_temporary_cleanup_on_success_and_failure(self):
        for kind in ("packed", "likelihood"):
            G, _, _, _ = makeEmFixture(kind, 29, 87, 3)
            idx, rest = np.arange(31, dtype=np.uint32), np.arange(31, 87, dtype=np.uint32)
            s = np.arange(29, dtype=np.uint32)
            limit = 3 * (12 * 87 if kind == "likelihood" else 8 + 14)
            name = "splitLikelihoodSamples" if kind == "likelihood" else "splitSamples"
            temporary, split = tempfile.TemporaryFile, getattr(shared, name)
            for fail in (False, True):
                files, sizes = [], []
                with tempfile.TemporaryDirectory() as dr:

                    def out(*args, **kw):
                        kw["dir"] = dr
                        f = temporary(*args, **kw)
                        files.append(f)
                        return f

                    def copy(B, A, C, *args, **kw):
                        sizes.append(A.nbytes + C.nbytes)
                        self.assertLessEqual(sizes[-1], limit)
                        if fail and len(sizes) == 2:
                            raise OSError("sample split failed")
                        return split(B, A, C, *args, **kw)

                    with (
                        self.subTest(kind=kind, fail=fail),
                        patch.object(utils.tempfile, "TemporaryFile", side_effect=out),
                        patch.object(shared, name, side_effect=copy),
                    ):
                        if fail:
                            with self.assertRaisesRegex(OSError, "sample split failed"):
                                utils._sampleData(G, s, idx, rest, limit)
                        else:
                            A, C = utils._sampleData(G, s, idx, rest, limit)
                            refs = [weakref.ref(x["data"].base) for x in (A, C)]
                            del A, C
                            self.assertTrue(all(ref() is None for ref in refs))
                    self.assertTrue(all(f.closed for f in files))
                    self.assertEqual(list(Path(dr).iterdir()), [])


### Check the shared CPU path and its activation boundaries
class SampleSubsetTest(unittest.TestCase):
    def test_initializer_matches_explicit_packed_pipeline(self):
        checkCap(self, False, 87)

    def test_initializer_matches_explicit_likelihood_pipeline(self):
        checkCap(self, False, 87, kind="likelihood")

    def test_likelihood_default_cap_preserves_a_small_projection_tail(self):
        G = makeLikelihoodFixture(139, 50_003, 5)[1]

        # Keep the cap/tail check away from a nearly tied SVD cutoff
        f = np.empty(139, np.float32)
        kernels.estimateFreq(G, f)
        s = utils.initializationMarkers(139, 50, np.random.default_rng(42), seed=42)
        x = np.empty((50, 50_003), np.float32)
        utils._centeredChunk(G, x, f, 0, s)
        x = x.astype(np.float64)
        d = np.linalg.eigvalsh(x @ x.T)
        self.assertGreater(d[-4] - d[-5], 0.1 * d[-4])
        del x
        center = utils._centeredChunk

        def decode(G, X, f, b, s=None):
            center(G, X, f, b, s)
            if s is not None:
                np.nextafter(X, np.float32(np.inf), out=X)

        with patch.object(utils, "_centeredChunk", side_effect=decode):
            checkCap(self, False, 50_003, kind="likelihood", n=50_000, G=G)

    def test_likelihood_sample_pipeline_rejects_inaccurate_centering(self):
        center = utils._centeredChunk

        def decode(G, X, f, b, s=None):
            center(G, X, f, b, s)
            if s is not None:
                X[0, 0] += np.float32(1e-3)

        with (
            patch.object(utils, "_centeredChunk", side_effect=decode),
            self.assertRaises(AssertionError),
        ):
            checkCap(self, False, 87, kind="likelihood")

    def test_cap_preserves_restart_and_small_panel_paths(self):
        n = 31
        for kind, N, ordered, draw in (
            ("packed", n, False, True),
            ("likelihood", n, False, True),
            ("likelihood", 53, True, True),
            ("likelihood", 53, False, False),
            ("packed", 53, True, True),
            ("packed", 53, False, False),
        ):
            G, p, q, rng = makeEmFixture(kind, 139, N, 3)
            fit = partial(
                functions.likelihoodRun if kind == "likelihood" else functions.sqpRun, subset=True
            )
            with (
                self.subTest(kind=kind, N=N, ordered=ordered, draw=draw),
                patch.object(defaults, "INITIALIZATION_SAMPLES", n),
                patch.object(utils, "_refineSamples", side_effect=AssertionError("Capped samples")),
            ):
                utils._refineSubset(
                    G,
                    p[:50],
                    q,
                    np.arange(50, dtype=np.uint32),
                    {"iter": 1},
                    fit,
                    order=rng.permutation(N) if ordered else None,
                    rng=rng if draw else None,
                )

    def test_unobserved_samples_skip_both_fits_without_mutation(self):
        G, p, q, rng = makeEmFixture("packed", 139, 53, 3)
        g = _unpack(G)
        draw = np.random.default_rng(np.random.SeedSequence([42, 53, 0x53414D50, 0]))
        idx = draw.choice(53, 31, replace=False)
        rest = np.setdiff1d(np.arange(53), idx)
        for i in (idx[0], rest[0]):
            x = g.copy()
            x[:50, i] = 9
            fit = Mock(side_effect=AssertionError("Unobserved sample"))
            P, Q = p[:50].copy(), q.copy()
            run = {"seed": 42}
            with patch.object(defaults, "INITIALIZATION_SAMPLES", 31):
                res = utils._refineSubset(
                    packGenotypes(x), P, Q, np.arange(50, dtype=np.uint32), run, fit, rng=rng
                )
            self.assertIsNone(res)
            self.assertNotIn("init", run)
            np.testing.assert_array_equal(P, p[:50])
            np.testing.assert_array_equal(Q, q)

    def test_optimizer_errors_release_both_mapped_sample_panels(self):
        for kind in ("packed", "likelihood"):
            G, p, q, rng = makeEmFixture(kind, 139, 87, 3)
            for fail in (1, 2):
                refs = []

                def fit(X, *args, **kw):
                    self.assertTrue(X["mapped"])
                    refs.append(weakref.ref(X["data"].base))
                    if len(refs) == fail:
                        raise OSError("sample fit failed")
                    return {
                        "like": 0.0,
                        "iter": 1,
                        "elapsed": 0.0,
                        "conv": False,
                        "status": "iteration limit",
                    }

                with (
                    self.subTest(kind=kind, fail=fail),
                    patch.object(defaults, "INITIALIZATION_SAMPLES", 31),
                    self.assertRaisesRegex(OSError, "sample fit failed"),
                ):
                    utils._refineSubset(
                        G,
                        p[:50].copy(),
                        q.copy(),
                        np.arange(50, dtype=np.uint32),
                        {"seed": 42},
                        fit,
                        limit=66,
                        rng=rng,
                    )
                self.assertTrue(all(ref() is None for ref in refs))


### Check both CUDA SVD dispatches and streamed Q projection
class SampleSubsetCudaTest(unittest.TestCase):
    def test_likelihood_default_cap_preserves_a_small_projection_tail(self):
        cp = loadCupy()
        try:
            checkCap(self, True, 50_003, kind="likelihood", n=50_000)
        finally:
            gpu._releaseCuda(cp)

    def test_initializer_matches_explicit_pipeline_on_both_svd_backends(self):
        cp = loadCupy()
        try:
            for kind in ("packed", "likelihood"):
                for N in (87, 269):
                    with self.subTest(kind=kind, N=N):
                        checkCap(self, True, N, kind=kind)
        finally:
            gpu._releaseCuda(cp)

    def test_streamed_sample_projection_matches_reference(self):
        cp = loadCupy()
        try:
            for kind in ("packed", "likelihood"):
                with self.subTest(kind=kind):
                    checkCap(self, True, 269, streamed=True, kind=kind)
        finally:
            gpu._releaseCuda(cp)
