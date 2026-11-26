"""Check bounded subset refinement, sample splitting, and fixed-Q projection."""

__author__ = "Jonas Meisner"

import os
import tempfile
import unittest
import weakref
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from helpers import (
    _unpack,
    assertValid,
    cudaSession,
    foldMask,
    makeEmFixture,
    makeLikelihoodFixture,
    packGenotypes,
    sharedAls,
    sharedCenter,
    writePlink,
)

from fastmixture2 import defaults, functions, gpu, kernels, plink, shared, svd, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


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
    mixed = device or m * n >= 1 << 20
    tol = 3e-6 if mixed else 1e-12
    np.testing.assert_allclose(
        run["init"]["like"], kernels.loglikeMissing(wrap(g[s]), p[s], q), atol=1e-7, rtol=1e-12
    )
    np.testing.assert_allclose(
        run["init"]["like"], exact, atol=1e-7, rtol=1e-7 if device else 1e-8 if mixed else 1e-12
    )
    np.testing.assert_allclose(p, p0, atol=tol, rtol=0)
    np.testing.assert_allclose(q, q0, atol=tol, rtol=0)
    if gl:
        np.testing.assert_allclose(q[[idx[0], rest[0]]], empty, atol=2e-12, rtol=0)
    test.assertIn(f"{n}/{N} joint samples", messages[-1])
    test.assertIn("Q iterations", messages[-1])
    assertValid(p, q)


### Compare real kernels with the explicit subset and projection sequence
def checkPipeline(test, device, N, M=139, mapped=False, streamed=False, seed=None, cp=None):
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
            stream = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
            D = stream(cp, np, G, P, Q, max_bytes=17 * G["data"][0].nbytes, exact=True)
            test.assertEqual(D["chunk"], 17)
            seen.append(G["mapped"])
            return gpu._prepareOptimizer(D, y, fixed)

        with (
            test.subTest(device=device, N=N, M=M, mapped=mapped, seed=seed, kind=kind),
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
            test.assertEqual(results[0][2], results[1][2])
            for key in ("iter", "conv", "status", "markers"):
                test.assertEqual(results[0][3][key], results[1][3][key])
            np.testing.assert_allclose(
                results[0][3]["like"],
                results[1][3]["like"],
                atol=1e-10,
                rtol=1e-8 if device else 1e-12,
            )
            tol = 3e-6 if device else 1e-12
            for a, b in zip(results[0][:2], results[1][:2], strict=True):
                np.testing.assert_allclose(a, b, atol=tol, rtol=0)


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
            np.testing.assert_allclose(res["like"], kernels.loglike(G, p, q), atol=1e-7, rtol=1e-12)


### Preserve input values and bound sample-split output buffers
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
            split = getattr(shared, name)
            for fail in (False, True):
                files, sizes = [], []
                with tempfile.TemporaryDirectory() as dr:

                    def copy(B, A, C, *args, **kw):
                        sizes.append(A.nbytes + C.nbytes)
                        self.assertLessEqual(sizes[-1], limit)
                        if fail and len(sizes) == 2:
                            raise OSError("sample split failed")
                        return split(B, A, C, *args, **kw)

                    with (
                        self.subTest(kind=kind, fail=fail),
                        patch.object(
                            utils.tempfile, "TemporaryFile", side_effect=_trackTempFiles(dr, files)
                        ),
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


### Build a TemporaryFile wrapper that pins created files to one directory
def _trackTempFiles(dr, files):
    temporary = tempfile.TemporaryFile

    def out(*args, **kw):
        kw["dir"] = dr
        f = temporary(*args, **kw)
        files.append(f)
        return f

    return out


### Check bounded marker-subset copying, row order, and temporary-file cleanup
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
                with tempfile.TemporaryDirectory() as dr:
                    with (
                        self.subTest(kind=kind, limit=limit),
                        patch.object(
                            utils.tempfile, "TemporaryFile", side_effect=_trackTempFiles(dr, files)
                        ),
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
            with tempfile.TemporaryDirectory() as dr:
                with (
                    self.subTest(error=error),
                    patch.object(
                        utils.tempfile, "TemporaryFile", side_effect=_trackTempFiles(dr, files)
                    ),
                    self.assertRaisesRegex(OSError, f"subset {error} failed"),
                ):
                    utils._refineSubset(X, p[:50], q, s, {}, fit, 3 * row)
                self.assertTrue(files[0].closed)
                self.assertEqual(list(Path(dr).iterdir()), [])
                self.assertTrue(all(ref() is None for ref in refs))


### Check native decoding, least squares, and bounded projection tiles
class ProjectionTest(unittest.TestCase):
    def test_indexed_likelihood_centering_matches_large_materialized_panels(self):
        s = np.array([6, 1, 4, 0], np.uint32)
        for n in (50_000, 50_003):
            G, _, _, _ = makeEmFixture("likelihood", 7, n, 3)
            G["data"][:, -3:] = np.float32(1 / 3)
            f = np.empty(7, np.float32)
            kernels.estimateFreq(G, f)
            L = np.ascontiguousarray(G["data"][s])
            p = f[s].astype(float)[:, None]
            x = L.astype(float)
            w = x * np.stack(np.broadcast_arrays((1 - p) ** 2, 2 * p * (1 - p), p**2), axis=2)
            ref = (w[..., 1] + 2 * w[..., 2]) / w.sum(axis=2) - 2 * p
            flat = np.ptp(L, axis=2) == 0
            ref[flat] = 0.0
            for b, e in ((0, 3), (1, 4)):
                a, c = (np.full((e - b + 2, n), 12345.0, np.float32) for _ in range(2))
                svd.likelihoodChunkIndexed(G["data"], a[1:-1], s, f, b)
                svd.likelihoodChunk(L, c[1:-1], f[s], b)
                with self.subTest(samples=n, span=(b, e)):
                    for out in (a, c):
                        np.testing.assert_allclose(
                            out[1:-1], ref[b:e], atol=4 * np.finfo(np.float32).eps, rtol=0
                        )
                        np.testing.assert_array_equal(out[1:-1][flat[b:e]], 0.0)
                        np.testing.assert_array_equal(out[[0, -1]], 12345.0)

    def test_likelihood_widening_preserves_float32_values_and_masks(self):
        G, _, _, _ = makeEmFixture("likelihood", 139, 53, 5)
        L = G["data"]
        L[:4] = np.eye(3, dtype=np.float32)[np.arange(4) % 3, None]
        L[4] = np.float32(1.0 / 3.0)
        L[5] = [1e-30, 1e-20, 1.0]
        L.setflags(write=False)
        f = np.linspace(0.0, 1.0, len(L), dtype=np.float32)
        f[:8] = [0.0, -0.0, 1e-30, 1e-5, 0.5, 1.0 - 1e-5, 1.0, 0.1]
        flat = (L[:, :, 0] == L[:, :, 1]) & (L[:, :, 1] == L[:, :, 2])
        for fold in (-1, 1):
            mask = flat | foldMask(L.shape[:2], fold, 3, 429) if fold >= 0 else flat
            for b, e in ((0, 7), (3, 131), (131, 139)):
                with self.subTest(fold=fold, span=(b, e)):
                    x = np.empty((e - b, 53), dtype=np.float32)
                    y = np.full((e - b + 2, 53), 12345.0)
                    svd.likelihoodChunk(L, x, f, b, fold, 3, 429)
                    svd.likelihoodChunk64(L, y[1:-1], f, b, fold, 3, 429)
                    z = y[1:-1]
                    # Compiled specializations can round FP32 centering differently
                    np.testing.assert_allclose(z, x, atol=4 * np.finfo(np.float32).eps, rtol=0)
                    np.testing.assert_array_equal(z[mask[b:e]].view(np.uint64), 0)
                    np.testing.assert_array_equal(y[[0, -1]], 12345.0)

    def test_small_projection_allocates_only_the_marker_count(self):
        for kind in ("packed", "likelihood"):
            G, _, Q, _ = makeEmFixture(kind, 7, 13, 3)
            f = np.empty(7, dtype=np.float32)
            kernels.estimateFreq(G, f)
            X = np.empty((7, 13), dtype=np.float32)
            utils._centeredChunk(G, X, f, 0)
            ref = X.astype(float) @ np.ascontiguousarray(utils._projectCoef(Q).T)
            ref *= 0.5
            ref += f[:, None]
            np.clip(ref, 1e-5, 1.0 - 1e-5, out=ref)
            with self.subTest(kind=kind), patch.object(np, "empty", wraps=np.empty) as alloc:
                p = utils._projectP(G, f, Q)
                tiles = [
                    c.args[0]
                    for c in alloc.call_args_list
                    if isinstance(c.args[0], tuple) and len(c.args[0]) == 2 and c.args[0][1] == 13
                ]
                self.assertEqual(tiles, [(7, 13)])
                if kind == "likelihood":
                    np.testing.assert_allclose(p, ref, atol=4 * np.finfo(np.float32).eps, rtol=0)
                else:
                    np.testing.assert_array_equal(p, ref)

    def test_projection_matches_dense_least_squares_and_allele_flips(self):
        rng = np.random.default_rng(791)
        M, N = 139, 53
        g = rng.integers(0, 3, (M, N), dtype=np.uint8)
        G = packGenotypes(g)
        G["data"].setflags(write=False)
        f = (g.mean(axis=1) * 0.5).astype(np.float32)
        f.setflags(write=False)
        decode = svd.plinkChunkPacked64
        for K, singular in ((2, False), (5, False), (5, True), (16, False)):
            q = rng.dirichlet(np.full(K, 0.7), N)
            if singular:
                q[:, -1] = q[:, -2]
                q /= q.sum(axis=1, keepdims=True)
            q.setflags(write=False)
            before = q.copy()
            x = g.astype(float) - 2.0 * f[:, None]
            ref = np.clip(
                f[:, None] + 0.5 * x @ np.linalg.pinv(q, rcond=defaults.ALS_RCOND).T,
                1e-5,
                1.0 - 1e-5,
            )
            for qr in (False, True):
                seen = []

                def center(B, tile, freq, samples, b, rows=None):
                    self.assertLessEqual(tile.shape[0], 13)
                    self.assertEqual(tile.dtype, np.float64)
                    self.assertEqual(samples, N)
                    seen.append((b, tile.shape[0]))
                    return decode(B, tile, freq, samples, b, rows=rows)

                normal = utils._alsNormal
                with (
                    self.subTest(K=K, singular=singular, qr=qr),
                    patch.object(defaults, "SVD_CHUNK_MARKERS", M),
                    patch.object(defaults, "SVD_WORKSPACE_BYTES", 13 * 8 * N),
                    patch.object(svd, "plinkChunkPacked64", side_effect=center),
                    patch.object(
                        utils, "_alsNormal", side_effect=(lambda *_: None) if qr else normal
                    ),
                    patch.object(np.linalg, "qr", wraps=np.linalg.qr) as fallback,
                ):
                    p = utils._projectP(G, f, q)
                    self.assertEqual(fallback.call_count, int(qr or singular))
                    self.assertEqual(seen[-1], (130, 9))
                    p1 = utils._projectP(packGenotypes(2 - g), 1.0 - f, q)
                self.assertEqual(p.dtype, np.float64)
                np.testing.assert_allclose(p, ref, atol=3e-6, rtol=0)
                np.testing.assert_allclose(p1, 1.0 - p, atol=3e-6, rtol=0)
                np.testing.assert_array_equal(q, before)
                assertValid(p, q)

        gl, _, q_gl, _ = makeEmFixture("likelihood", M, N, 3)
        f_gl = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(gl, f_gl, empty=-1.0)
        h = f_gl.astype(float)[:, None]
        x = gl["data"].astype(float)
        w = x * np.stack(np.broadcast_arrays((1 - h) ** 2, 2 * h * (1 - h), h * h), axis=2)
        x = (w[..., 1] + 2 * w[..., 2]) / w.sum(axis=2) - 2 * h
        ref_gl = np.clip(h + 0.5 * x @ np.linalg.pinv(q_gl).T, 1e-5, 1 - 1e-5)
        before_gl = q_gl.copy()
        with patch.object(defaults, "SVD_WORKSPACE_BYTES", 13 * 12 * N):
            p_gl = utils._projectP(gl, f_gl, q_gl)
        np.testing.assert_allclose(p_gl, ref_gl, atol=3e-6, rtol=0)
        np.testing.assert_array_equal(q_gl, before_gl)
        assertValid(p_gl, q_gl)


### Check subset selection, lifetimes, and initialization fallbacks
class SubsetPlanTest(unittest.TestCase):
    def test_als_releases_dead_factors_and_tiles_before_conversion(self):
        M, N, K, m, chunk = 19, 23, 3, 7, 5
        rng = np.random.default_rng(786)
        G = packGenotypes(rng.integers(0, 3, (M, N), dtype=np.uint8))
        f = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(G, f)
        s = utils.initializationMarkers(M, m, rng)
        U, S, V = utils.randomSVD(G, f, K - 1, m, chunk, 1, rng, s)
        full = rng.normal(size=(M, K - 1)).astype(np.float32)
        full[s] = U
        factors, finish = utils._alsFactors, utils._finishALS
        apply, normal = utils._alsApply, utils._alsNormal
        empty, contiguous = np.empty, np.ascontiguousarray
        refs = []

        def factor(*args):
            out = factors(*args)
            refs.extend(weakref.ref(a) for a in out)
            return out

        def alloc(shape, *args, **kw):
            out = empty(shape, *args, **kw)
            if out.shape in ((chunk, N), (chunk, K - 1)):
                refs.append(weakref.ref(out))
            return out

        def layout(*args, **kw):
            out = contiguous(*args, **kw)
            if out.shape == (N, K - 1):
                refs.append(weakref.ref(out))
            return out

        def done(P, Q, gl=False):
            self.assertTrue(all(ref() is None for ref in refs))
            return finish(P, Q, gl)

        def applyQ(*args, **kw):
            if mode in ("streamed", "qr") and len(refs) == 5:
                self.assertTrue(all(ref() is None for ref in refs[2:]))
            return apply(*args, **kw)

        for mode in ("subset", "full", "streamed", "qr"):
            refs.clear()
            with (
                self.subTest(mode=mode),
                patch.object(utils, "_alsFactors", new=factor),
                patch.object(utils, "_finishALS", new=done),
                patch.object(utils, "_alsApply", new=applyQ),
                patch.object(
                    utils, "_alsNormal", side_effect=(lambda *_: None) if mode == "qr" else normal
                ),
                patch.object(np, "empty", new=alloc),
                patch.object(np, "ascontiguousarray", new=layout),
            ):
                draw = np.random.default_rng(41)
                if mode == "subset":
                    P, Q = utils.factorALS(U, S, V, f[s], 2, 0.0, draw)
                elif mode == "full":
                    P, Q = utils.factorSub(U, full, S, V, f, s, 2, 0.0, draw)
                else:
                    P, Q = utils.factorSubStream(G, U, S, V, f, s, chunk, 2, 0.0, draw)
                self.assertEqual(len(refs), 5 if mode in ("streamed", "qr") else 2)
                assertValid(P, Q)

    def test_retained_factors_and_scratch_have_bounded_lifetimes(self):
        M, N, K, m = 67, 43, 3, 20
        G = packGenotypes(np.ones((M, N), dtype=np.uint8))
        refs, want = {}, {}

        def svd_fn(*args):
            out = (np.ones((m, K - 1)), np.ones(K - 1), np.ones((N, K - 1)))
            refs.update((name, weakref.ref(a)) for name, a in zip(("U", "S", "V"), out))
            return out

        def factor(*args, **kw):
            p, q = np.full((m, K), 0.4), np.full((N, K), 1.0 / K)
            refs["P"] = weakref.ref(p)
            return p, q

        def fit(X, P, Q, nrm, y, run, subset=False):
            self.assertTrue(subset)
            self.assertTrue(all(refs[name]() is None for name in ("U", "S", "V")))
            refs["X"] = weakref.ref(X["data"])
            P[:] = np.linspace(0.1, 0.9, m * K).reshape(m, K)
            Q[:] = [0.0, 0.25, 0.75]
            want["P"], want["Q"] = P.copy(), Q.copy()
            return {"iter": 1, "elapsed": 0.0, "status": "iteration limit"}

        def project(X, f, Q):
            self.assertEqual(set(refs), {"U", "S", "V", "P", "X"})
            self.assertTrue(all(refs[name]() is None for name in ("U", "S", "V", "X")))
            self.assertIsNotNone(refs["P"]())
            np.testing.assert_array_equal(Q, want["Q"])
            return np.full((M, K), 0.6)

        with (
            patch.object(defaults, "INITIALIZATION_MARKERS", m),
            patch.object(utils, "randomSVD", new=svd_fn),
            patch.object(utils, "factorALS", new=factor),
            patch.object(functions, "sqpRun", new=fit),
            patch.object(utils, "_projectP", new=project),
        ):
            p, q = utils.initializeUnsupervised(G, K, np.random.default_rng(1))
        s = utils.initializationMarkers(M, m, np.random.default_rng(1))
        keep = np.ones(M, dtype=bool)
        keep[s] = False
        np.testing.assert_array_equal(p[s], want["P"])
        np.testing.assert_array_equal(p[keep], np.full((M - m, K), 0.6))
        np.testing.assert_array_equal(q, want["Q"])
        self.assertIsNone(refs["P"]())
        assertValid(p, q)

    def test_subset_selection_boundaries_and_single_component_shortcut(self):
        N, m = 21, 20
        for kind in ("called", "missing", "likelihood"):
            g = (np.arange(43 * N).reshape(43, N) % 3).astype(np.uint8)
            if kind == "missing":
                g[0, 0] = 9
            G = (
                packGenotypes(g)
                if kind != "likelihood"
                else kernels.likelihoodData(np.full((43, N, 3), 1 / 3, dtype=np.float32))
            )
            with (
                self.subTest(kind=kind),
                patch.object(defaults, "INITIALIZATION_MARKERS", m),
                patch.object(shared, "countPackedRows", side_effect=AssertionError("Full scan")),
            ):
                self.assertEqual(utils._subsetMarkers(G, None), m)
                self.assertEqual(utils._subsetMarkers(G, {"iter": 0}), 0)
                self.assertEqual(utils._subsetMarkers(kernels.foldView(G, 0, 3, 19), None), 0)
                for rows in (m - 1, m, m + 1, 2 * m - 1, 2 * m):
                    small = {**G, "data": G["data"][:rows]}
                    self.assertEqual(utils._subsetMarkers(small, None), m if rows > m else 0)

        for M in (49_999, 50_000, 50_001, 99_999, 100_000):
            G = kernels.packedGenotypes(np.full((M, 1), 255, dtype=np.uint8), 1)
            with self.subTest(M=M):
                self.assertEqual(utils._subsetMarkers(G, None), 50_000 if M > 50_000 else 0)

        G = packGenotypes(np.ones((67, 43), dtype=np.uint8))
        with (
            patch.object(utils, "randomSVD", side_effect=AssertionError("Ran SVD")),
            patch.object(utils, "_subsetMarkers", side_effect=AssertionError("Selected subset")),
        ):
            p, q = utils.initializeUnsupervised(G, 1, np.random.default_rng(1))
            np.testing.assert_array_equal(p, np.full((67, 1), 0.5))
            np.testing.assert_array_equal(q, np.ones((43, 1)))

    def test_masked_folds_and_zero_iterations_keep_svd_als(self):
        M, N, K = 67, 43, 3
        g = (np.arange(M * N).reshape(M, N) % 3).astype(np.uint8)
        called = packGenotypes(g)
        fold = kernels.foldView(called, 0, 3, 19)
        p, q = np.full((M, K), 0.4), np.full((N, K), 1.0 / K)

        for mode, G in (("fold", fold), ("zero iterations", called)):
            seen = []

            def svd_fn(X, f, rank, B, chunk, powers, rng, s):
                seen.append((B, powers))
                return np.ones((B, rank)), np.ones(rank), np.ones((N, rank))

            def freq(X, out, empty):
                out.fill(0.5)

            run = {"iter": 0 if mode == "zero iterations" else 3, "init": {"stale": True}}
            with (
                self.subTest(mode=mode),
                patch.object(defaults, "INITIALIZATION_MARKERS", 30),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 7),
                patch.object(kernels, "estimateFreq", side_effect=freq),
                patch.object(utils, "randomSVD", side_effect=svd_fn),
                patch.object(utils, "factorSubStream", return_value=(p, q)) as factor,
                patch.object(functions, "sqpRun", side_effect=AssertionError("Refined fallback")),
            ):
                P, Q = utils.initializeUnsupervised(
                    G, K, np.random.default_rng(1), strict=False, run=run
                )
                self.assertEqual(seen, [(30, 7)])
                self.assertNotIn("als", factor.call_args.kwargs)
                self.assertNotIn("init", run)
            assertValid(P, Q)


### Compare the public initializer with native SQP and an explicit seeded pipeline
class SubsetKernelTest(unittest.TestCase):
    def test_subset_handoff_keeps_accepted_state_without_em_maps(self):
        rng = np.random.default_rng(795)
        g = rng.integers(0, 3, (139, 53), dtype=np.uint8)
        g[::13, ::7] = 9
        G = packGenotypes(g)
        nrm = np.full(53, 278.0)
        shared.countPackedRows(G["data"], nrm, 53)
        p0 = rng.uniform(0.1, 0.9, (139, 5))
        q0 = rng.dirichlet(np.ones(5), 53)
        candidate = functions._sqpCandidate
        for mode in ("small gain", "rejected proposal", "nonfinite proposal", "iteration budget"):
            calls, expected, saved = [], {}, []

            def step(G, P, Q, P1, P2, Q1, Q2, S, Z, like, L, y, tol):
                calls.append(True)
                L1, first = candidate(G, P, Q, P1, P2, Q1, Q2, S, Z, like, L, y, tol)
                if mode == "rejected proposal":
                    return L - 1.0, first
                if mode == "nonfinite proposal":
                    return np.nan, first
                expected.update(
                    p=(P1 if first else P2).copy(), q=(Q1 if first else Q2).copy(), like=L1
                )
                return L1, first

            def save(P, Q, L, it):
                saved.append((P.copy(), Q.copy(), L, it))

            opt = {
                "iter": 5,
                "tole": 1e9 if mode == "small gain" else 0.0,
                "check": 1,
                "quiet": True,
                "save": save,
            }
            before = opt.copy()
            p, q = p0.copy(), q0.copy()
            with (
                self.subTest(mode=mode),
                patch.object(functions, "_sqpCandidate", side_effect=step),
                patch.object(functions, "_emCandidate", side_effect=AssertionError("Subset EM/QN")),
            ):
                res = functions.sqpRun(G, p, q, nrm, None, opt, subset=True)
            limit = mode == "iteration budget"
            self.assertEqual(res["status"], "iteration limit" if limit else "subset handoff")
            self.assertFalse(res["conv"])
            self.assertEqual(res["iter"], 5 if limit else 1)
            self.assertEqual(len(calls), res["iter"])
            self.assertEqual(opt, before)
            if mode in ("rejected proposal", "nonfinite proposal"):
                np.testing.assert_array_equal(p, p0)
                np.testing.assert_array_equal(q, q0)
            else:
                np.testing.assert_array_equal(p, expected["p"])
                np.testing.assert_array_equal(q, expected["q"])
                self.assertEqual(res["like"], expected["like"])
            np.testing.assert_array_equal(saved[-1][0], p)
            np.testing.assert_array_equal(saved[-1][1], q)
            self.assertEqual(saved[-1][2:], (res["like"], res["iter"]))
            np.testing.assert_allclose(
                res["like"], kernels.loglikeMissing(G, p, q), atol=1e-8, rtol=1e-12
            )
            assertValid(p, q)

        p, q = p0.copy(), q0.copy()
        opt = {"iter": 5, "tole": 1e9, "check": 1, "quiet": True}
        with patch.object(functions, "_emCandidate", wraps=functions._emCandidate) as em:
            res = functions.sqpRun(G, p, q, nrm, None, opt)
        self.assertTrue(res["conv"])
        self.assertGreater(em.call_count, 0)

    def test_cli_keeps_subset_logs_and_checkpoints_separate(self):
        rng = np.random.default_rng(794)
        M, N, K, m = 139, 53, 6, 67
        g = rng.integers(0, 3, (M, N), dtype=np.uint8)
        sqp_run, seen = functions.sqpRun, []

        def fit(G, P, Q, nrm, y, run, L0=None, fixed=False, subset=False):
            res = sqp_run(G, P, Q, nrm, y, run, L0=L0, fixed=fixed, subset=subset)
            seen.append((P.shape[0], run.copy(), res, subset))
            return res

        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            prefix, output, ckpt = root / "panel", root / "fit", root / "fit.npz"
            writePlink(prefix, g)
            args = ["--bfile", str(prefix), "--K", str(K), "--iter", "3", "--tole", "0"]
            args += ["--threads", os.environ.get("OMP_NUM_THREADS", "1")]
            args += ["--checkpoint", str(ckpt), "--out", str(output)]
            args = buildParser().parse_args(args)
            console = StringIO()
            with (
                patch.object(defaults, "INITIALIZATION_MARKERS", m),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
                patch.object(functions, "sqpRun", side_effect=fit),
                patch.object(app, "saveCheckpoint", wraps=app.saveCheckpoint) as save,
                redirect_stdout(console),
            ):
                app.main(args)
            self.assertEqual([x[0] for x in seen], [m, M])
            self.assertEqual([x[3] for x in seen], [True, False])
            for key in ("save", "off", "log"):
                self.assertNotIn(key, seen[0][1])
            self.assertIn("save", seen[1][1])
            self.assertGreater(save.call_count, 0)
            for call in save.call_args_list:
                self.assertEqual(call.args[1].shape, (M, K))
                self.assertEqual(call.args[2].shape, (N, K))
                self.assertLessEqual(call.args[4], 3)
            p, q, like, it = app.loadCheckpoint(
                ckpt, M, N, K, "unsupervised", 42, source=app.inputKey(args)
            )
            self.assertEqual((it, it), (3, seen[1][2]["iter"]))
            assertValid(p, q)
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

    def test_initializer_matches_seeded_pipeline_and_isolates_run_settings(self):
        fit = functions.sqpRun
        cases = [(K, 103, 53, 50, 3) for K in (2, 5, 9, 16)]
        cases.append((128, 263, 137, 131, 1))
        for K, M, N, m, it in cases:
            rng = np.random.default_rng(792)
            g = rng.integers(0, 3, (M, N), dtype=np.uint8)
            G = packGenotypes(g)
            f = (g.mean(axis=1) * 0.5).astype(np.float32)
            G["freq"] = f
            s = utils.initializationMarkers(M, m, np.random.default_rng(793))
            sub = packGenotypes(g[s])
            sub["freq"] = f[s].copy()
            r0, r1 = np.random.default_rng(793), np.random.default_rng(793)
            messages = []
            save = Mock(side_effect=AssertionError("Saved subset checkpoint"))
            run = {
                "iter": it,
                "tole": 7e-10,
                "check": 9,
                "off": 100,
                "L0": 1e99,
                "save": save,
                "log": messages.append,
                "init": {"stale": True},
            }

            def refine(X, P, Q, nrm, y, opts, subset=False):
                self.assertTrue(subset)
                self.assertEqual(
                    opts,
                    {
                        "iter": it,
                        "tole": 7e-10,
                        "check": 1,
                        "quiet": True,
                        "gpu": False,
                        "scratch_log": messages.append,
                    },
                )
                self.assertIsNone(y)
                np.testing.assert_array_equal(X["data"], sub["data"])
                np.testing.assert_array_equal(nrm, np.full(N, 2.0 * m))
                return fit(X, P, Q, nrm, y, opts, subset=subset)

            with (
                self.subTest(K=K),
                patch.object(defaults, "INITIALIZATION_MARKERS", m),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                patch.object(defaults, "ALS_MAX_ITERATIONS", it),
                patch.object(utils, "factorALS", side_effect=sharedAls()) as als,
            ):
                p0, q0 = utils.initializeUnsupervised(sub, K, r0)
                fit(
                    sub,
                    p0,
                    q0,
                    np.full(N, 2.0 * m),
                    None,
                    {"iter": it, "tole": 7e-10, "check": 1, "quiet": True},
                    subset=True,
                )
                ps = p0
                p0 = utils._projectP(G, f, q0)
                p0[s] = ps
                del ps
                with patch.object(functions, "sqpRun", side_effect=refine) as stage:
                    p, q = utils.initializeUnsupervised(G, K, r1, run=run)
                self.assertEqual((als.call_count, stage.call_count), (2, 1))
                save.assert_not_called()
                self.assertEqual((run["init"]["markers"], run["init"]["iter"]), (m, it))
                self.assertEqual(len(messages), 2)
                self.assertTrue(messages[0].startswith("ALS iterations: "))
                self.assertGreaterEqual(int(messages[0].split(": ")[1]), 1)
                self.assertLessEqual(int(messages[0].split(": ")[1]), it)
                self.assertIn(f"{m} SNPs | {it} SQP iterations", messages[1])
                self.assertEqual(r0.bit_generator.state, r1.bit_generator.state)
                np.testing.assert_allclose(p, p0, atol=2e-6, rtol=0)
                np.testing.assert_allclose(q, q0, atol=2e-6, rtol=0)
                self.assertEqual((p.dtype, q.dtype), (np.float64, np.float64))
                assertValid(p, q)
                self.assertTrue(np.isfinite(kernels.loglikeMissing(G, p, q)))


### Check the shared CPU sample-cap and subset-mode paths
class SampleSubsetTest(unittest.TestCase):
    def test_initializer_matches_explicit_sample_cap_pipeline(self):
        for kind in ("packed", "likelihood"):
            with self.subTest(kind=kind):
                checkCap(self, False, 87, kind=kind)

    def test_likelihood_default_cap_preserves_a_small_projection_tail(self):
        G = makeLikelihoodFixture(139, 50_003, 5)[1]
        # Keep the cap/tail check away from a nearly tied SVD cutoff
        f = np.empty(139, np.float32)
        kernels.estimateFreq(G, f)
        s = utils.initializationMarkers(139, 50, np.random.default_rng(42), seed=42)
        x = np.empty((50, 50_003), np.float32)
        utils._centeredChunk(G, x, f, 0, s)
        d = np.linalg.eigvalsh(x.astype(np.float64) @ x.astype(np.float64).T)
        self.assertGreater(d[-4] - d[-5], 0.1 * d[-4])
        del x
        center = utils._centeredChunk

        def decode(G, X, f, b, s=None):
            center(G, X, f, b, s)
            if s is not None:
                np.nextafter(X, np.float32(np.inf), out=X)

        with patch.object(utils, "_centeredChunk", side_effect=decode):
            checkCap(self, False, 50_003, kind="likelihood", n=50_000, G=G)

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

        G["data"][:, 0] = np.uint8(0x55)
        fit = Mock(side_effect=AssertionError("Unobserved subset sample"))
        run = {}
        utils._refineSubset(G, p[:50], q, np.arange(50), run, fit)
        fit.assert_not_called()
        self.assertNotIn("init", run)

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

    def test_subset_modes_preserve_pipeline_handoff_and_storage(self):
        checkHandoff(self, False)
        checkFull(self, False, 53)
        checkStorage(self, False, 53)
        for M, mapped, seed in (
            (139, False, 42),
            (139, False, None),
            (51, False, None),
            (99, False, None),
            (73, True, None),
        ):
            checkPipeline(self, False, 53, M=M, mapped=mapped, seed=seed)


### Check CUDA subset refinement, sample caps, and streamed Q projection
class SampleSubsetCudaTest(unittest.TestCase):
    def test_likelihood_default_cap_preserves_a_small_projection_tail(self):
        with cudaSession():
            G = makeLikelihoodFixture(139, 50_003, 5)[1]
            checkCap(self, True, 50_003, kind="likelihood", n=50_000, G=G)

    def test_sample_cap_pipeline_covers_both_svd_backends_and_streaming(self):
        with cudaSession():
            for kind in ("packed", "likelihood"):
                for N, streamed in ((87, False), (269, False), (269, True)):
                    with self.subTest(kind=kind, N=N, streamed=streamed):
                        checkCap(self, True, N, streamed=streamed, kind=kind)

    def test_subset_modes_cover_both_svd_backends_handoff_and_async_streaming(self):
        with cudaSession() as cp:
            checkHandoff(self, True)
            for N in (53, 269):
                checkPipeline(self, True, N, seed=42, cp=cp)
                checkPipeline(self, True, N, cp=cp)
                checkPipeline(self, True, N, M=73, mapped=True, cp=cp)
                checkFull(self, True, N)
                checkStorage(self, True, N)
            with patch.object(gpu, "_prepareAsyncTiles", wraps=gpu._prepareAsyncTiles) as prefetch:
                checkPipeline(self, True, 269, M=73, mapped=True, streamed=True, cp=cp)
            self.assertEqual(prefetch.call_count, 2)


if __name__ == "__main__":
    unittest.main()
