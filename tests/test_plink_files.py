"""Compare ordered chromosome inputs with the identical merged panel."""

__author__ = "Jonas Meisner"

import gc
import json
import tempfile
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from helpers import assertValid, cudaSession, writePlink

from fastmixture2 import defaults, functions, gpu, kernels, plink, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Write identical merged and partitioned rows with global marker metadata
def panel(root, M=139, N=53):
    rng = np.random.default_rng(2901)
    g = rng.integers(0, 3, (M, N), dtype=np.uint8)
    g[::7, ::9] = 9
    cuts = (0, 1, M // 2, M)
    paths, rows = [], []
    for i, (b, e) in enumerate(zip(cuts[:-1], cuts[1:], strict=True), start=1):
        p = root / f"chr{i}"
        bim = "".join(f"{i} rs{j} {(j - b) * 0.2} {j + 1} A C\n" for j in range(b, e))
        writePlink(p, g[b:e], bim=bim)
        paths.append(p)
        rows.append(bim)
    merged = root / "merged"
    writePlink(merged, g, bim="".join(rows))
    return merged, paths, g


### Check bounded reads, source validation and metadata ordering
class PlinkFilesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.merged, self.paths, self.g = panel(self.root)

    def test_identical_fam_validation_preserves_non_id_metadata_fallback(self):
        a, an, _, _ = utils.readPlink(self.paths)
        fam = self.paths[1].with_suffix(".fam")
        rows = fam.read_text().splitlines()
        row = rows[-1].split()
        row[-1] = "1"
        rows[-1] = " ".join(row)
        fam.write_text("\n".join(rows) + "\n")
        ref = self.paths[0].with_suffix(".fam")
        with patch("builtins.open", wraps=open) as opened:
            b, bn, _, _ = utils.readPlink(self.paths)
        self.assertEqual(sum(Path(c.args[0]) == ref for c in opened.call_args_list), 1)
        np.testing.assert_array_equal(an, bn)
        np.testing.assert_array_equal(a["freq"], b["freq"])

        # Identical malformed files still require a validated reference
        for p in self.paths:
            p.with_suffix(".fam").write_text("F I 0 0 0\n")
        with self.assertRaisesRegex(ValueError, "Invalid FAM row 1"):
            utils.readPlink(self.paths)

    def test_mapping_preserves_bytes_order_addresses_and_ownership(self):
        a, an, M, N = utils.readPlink(self.merged)
        b, bn, m, n = utils.readPlink(self.paths)
        X = b["data"]
        self.assertIsInstance(X, dict)
        self.assertTrue(kernels.isMemoryMapped(b))
        self.assertEqual((M, N), (m, n))
        self.assertEqual(plink.layout(X), plink.layout(a["data"]))
        self.assertEqual(X["rows"].nbytes, M * np.dtype(np.uintp).itemsize)
        self.assertFalse(X["rows"].flags.writeable)
        np.testing.assert_array_equal(an, bn)
        np.testing.assert_array_equal(a["freq"], b["freq"])
        for start, part in zip(X["off"][:-1], X["parts"], strict=True):
            self.assertIsInstance(part, np.memmap)
            self.assertFalse(part.flags.writeable)
            self.assertTrue(
                np.shares_memory(next(plink.blocks(X, start, start + len(part)))[1], part)
            )
            expected = part.ctypes.data + np.arange(len(part), dtype=np.uintp) * part.shape[1]
            np.testing.assert_array_equal(X["rows"][start : start + len(part)], expected)
        idx = np.array([138, 0, 69, 1, 68, 69], np.uint32)
        np.testing.assert_array_equal(plink.takeRows(X, idx), a["data"][idx])
        for u in (idx, np.sort(idx), np.array([], np.int64), np.array([-1, 0, -70, -1])):
            buf = np.empty((len(u), X["shape"][1]), np.uint8)
            self.assertIs(plink.takeRows(X, u, out=buf), buf)
            np.testing.assert_array_equal(buf, a["data"][u])
        ref = weakref.ref(X["parts"][0])
        view = kernels.foldView(b, 1, 3, 71)
        del X, b
        gc.collect()
        self.assertIsNotNone(ref())
        self.assertTrue(np.isfinite(kernels.loglike(view, np.full((M, 1), 0.5), np.ones((N, 1)))))

    def test_access_advice_covers_readonly_mapped_parts(self):
        G, _, _, _ = utils.readPlink(self.paths)
        seen = []
        with ExitStack() as stack:
            for i, part in enumerate(G["data"]["parts"]):

                def advise(value, i=i):
                    seen.append((i, value))

                stack.enter_context(patch.object(part, "_mmap", SimpleNamespace(madvise=advise)))
            stack.enter_context(
                patch.object(plink, "mmap", SimpleNamespace(MADV_RANDOM=1, MADV_NORMAL=0))
            )
            plink.mappedAdvice(G["data"], np, "MADV_RANDOM")
            plink.mappedAdvice(G["data"], np, "MADV_NORMAL")
        self.assertEqual(seen, [(i, value) for value in (1, 0) for i in range(3)])

    def test_windowed_copies_blocks_and_bounds_never_gather_full_panel(self):
        X = utils.readPlink(self.paths)[0]["data"]
        merged = utils.readPlink(self.merged)[0]["data"]
        before = tuple(x.tobytes() for x in X["parts"])
        idx = np.array([0, 1, 69, 138], np.uint32)
        expected = plink.takeRows(X, idx)
        allocate = np.empty
        sizes = []

        def bounded(shape, *args, **kw):
            if isinstance(shape, tuple) and len(shape) == 2:
                self.assertLessEqual(shape[0], 17)
                sizes.append(shape[0])
            return allocate(shape, *args, **kw)

        with patch.object(np, "empty", side_effect=bounded):
            for b in range(0, len(self.g), 17):
                e = min(b + 17, len(self.g))
                out = np.empty((e - b, X["shape"][1]), np.uint8)
                np.testing.assert_array_equal(plink.copyRows(X, out, b), merged[b:e])
            np.testing.assert_array_equal(plink.takeRows(X, idx), expected)
        self.assertTrue(sizes)

        for b, e in ((0, 139), (0, 1), (1, 69), (68, 73), (69, 139), (138, 139), (139, 139)):
            H = np.full((e - b + 2, X["shape"][1]), 157, np.uint8)
            out = H[1:-1]
            with (
                self.subTest(start=b, end=e),
                patch.object(plink, "takeRows", side_effect=AssertionError("gather")),
                patch.object(np, "empty", side_effect=AssertionError("allocation")),
            ):
                result = plink.copyRows(X, out, b)
            self.assertIs(result, out)
            np.testing.assert_array_equal(out, merged[b:e])
            np.testing.assert_array_equal(H[[0, -1]], 157)

        for b, e in ((0, 139), (1, 69), (65, 73), (138, 139), (139, 139)):
            with patch.object(plink, "takeRows", side_effect=AssertionError("gather")):
                blocks = list(plink.blocks(X, b, e))
            j = 0
            for start, part in blocks:
                self.assertEqual(start, j)
                self.assertTrue(any(np.shares_memory(part, p) for p in X["parts"]))
                self.assertFalse(part.flags.writeable)
                np.testing.assert_array_equal(part, merged[b + j : b + j + len(part)])
                j += len(part)
            self.assertEqual(j, e - b)
        self.assertEqual(tuple(x.tobytes() for x in X["parts"]), before)

        for bad_idx in (
            np.array([139], np.uint32),
            np.array([np.iinfo(np.uint64).max], np.uint64),
            np.array([1.5]),
        ):
            with self.assertRaises(IndexError):
                plink.takeRows(X, bad_idx)
        for parts in ((), (np.empty((0, 2), np.uint8),), (np.empty((2, 2)),)):
            with self.assertRaises(ValueError):
                plink.packedFiles(parts)
        for out in (np.empty((2, X["shape"][1] + 1), np.uint8), np.empty((2, X["shape"][1]))):
            with self.assertRaises(ValueError):
                plink.copyRows(X, out)
        for b in (-1, 139):
            with self.assertRaises(IndexError):
                plink.copyRows(X, np.empty((1, X["shape"][1]), np.uint8), b)
        for b, e in ((-1, 1), (0, 140), (3, 2)):
            with self.assertRaises(IndexError):
                list(plink.blocks(X, b, e))

    def test_staging_copies_partitioned_rows_directly_with_and_without_workers(self):
        X = utils.readPlink(self.paths)[0]["data"]
        merged = utils.readPlink(self.merged)[0]["data"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for src in (merged, X):
                for workers in (None, pool):
                    for b, e in ((0, 17), (1, 139), (65, 73), (136, 139), (139, 139)):
                        H = np.full((e - b + 2, X["shape"][1]), 157, np.uint8)
                        with (
                            self.subTest(
                                partitioned=src is X, workers=workers is not None, start=b
                            ),
                            patch.object(plink, "takeRows", side_effect=AssertionError("gather")),
                            patch.object(np, "empty", side_effect=AssertionError("allocation")),
                        ):
                            for job in gpu._copyRows(H[1:-1], src, b, workers, 2):
                                job.result()
                        np.testing.assert_array_equal(H[1:-1], merged[b:e])
                        np.testing.assert_array_equal(H[[0, -1]], 157)

    def test_sample_counts_order_duplicates_and_partition_sizes_are_checked(self):
        fam = self.paths[1].with_suffix(".fam")
        original = fam.read_text()
        rows = original.splitlines(True)
        for content in (
            "".join(rows[::-1]),
            "".join(rows[:-1]),
            original.replace("I0", "OTHER", 1),
        ):
            fam.write_text(content)
            with self.assertRaisesRegex(ValueError, "sample"):
                utils.readPlink(self.paths)
        fam.write_text(original)
        with self.assertRaisesRegex(ValueError, "unique"):
            utils.readPlink([self.paths[0], self.paths[0]])
        alias = self.root / "alias"
        for ext in ("bed", "bim", "fam"):
            alias.with_suffix(f".{ext}").symlink_to(self.paths[0].with_suffix(f".{ext}"))
        with self.assertRaisesRegex(ValueError, "distinct"):
            utils.readPlink([self.paths[0], alias])
        bim = self.paths[2].with_suffix(".bim")
        original = bim.read_text()
        bim.write_text(original + "3 extra 0 999 A C\n")
        with self.assertRaisesRegex(ValueError, "marker count"):
            utils.readPlink(self.paths)
        self.assertEqual(plink.prefixes(self.merged), plink.prefixes([self.merged]))

    def test_metadata_checkpoint_keys_and_output_aliases_cover_every_file(self):
        self.assertEqual(
            list(utils.sampleRows(bfile=self.paths)), list(utils.sampleRows(bfile=self.merged))
        )
        self.assertEqual(
            list(utils.variantRows(bfile=self.paths)), list(utils.variantRows(bfile=self.merged))
        )
        self.assertEqual(utils.bootBlock(self.paths, 139), utils.bootBlock(self.merged, 139))
        args = buildParser().parse_args(["--bfile", *map(str, self.paths), "-k", "3"])
        key = app.inputKey(args)
        self.assertEqual(len(json.loads(key)), 9)
        args.bfile = list(reversed(args.bfile))
        self.assertNotEqual(app.inputKey(args), key)
        args.bfile.reverse()
        with self.assertRaisesRegex(ValueError, "aliases BIM input"):
            app._validatePaths(args, self.paths[-1].with_suffix(".bim"), "p", "se", "log", None)
        args.bfile = str(self.merged)
        single = app.inputKey(args)
        args.bfile = [args.bfile]
        self.assertEqual(app.inputKey(args), single)

    def test_native_statistics_em_scores_masks_and_svd_match_merged_rows(self):
        A, an, M, N = utils.readPlink(self.merged)
        B, bn, _, _ = utils.readPlink(self.paths)
        p, q = utils.initializeRandom(A, 5, np.random.default_rng(2902))
        u = np.array([0, 1, 68, 69, 70, 138], np.uint32)
        w = np.array([2, 0, 3, 1, 2, 1], np.uint32)
        for fold in (False, True):
            a, b = (kernels.foldView(x, 1, 3, 71) for x in (A, B)) if fold else (A, B)
            np.testing.assert_allclose(
                kernels.loglike(a, p, q), kernels.loglike(b, p, q), atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                kernels.loglikeWeighted(a, p, q, u, w),
                kernels.loglikeWeighted(b, p, q, u, w),
                atol=1e-10,
                rtol=0,
            )
            self.assertEqual(
                kernels.stoppingCountWeighted(a, u, w), kernels.stoppingCountWeighted(b, u, w)
            )
            np.testing.assert_allclose(
                kernels.devianceFold(a, p, q, 2, 3, 71),
                kernels.devianceFold(b, p, q, 2, 3, 71),
                atol=1e-10,
                rtol=0,
            )
            for tiled in (False, True):
                for weighted in (False, True):
                    out = []
                    for x in (a, b):
                        pp, t = p.copy(), np.zeros_like(q)
                        with patch.object(defaults, "EM_TILED_MIN_SAMPLES", 0 if tiled else 10**9):
                            if weighted:
                                kernels.batchW(x, p, pp, q, t, u, w)
                            else:
                                kernels.accelP(x, p, pp, q, t)
                        out.append((pp, t))
                    for x, y in zip(*out, strict=True):
                        np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)
            for score in (False, True):
                out = []
                for x in (a, b):
                    pp, qq = np.empty_like(p), np.empty_like(q)
                    S = functions.sqpState(p, q, m_chunk=29, n_chunk=13, score=score)
                    ll = functions.sqpMap(x, p, q, pp, qq, S, score=score)
                    out.append((pp, qq, ll))
                for x, y in zip(out[0][:2], out[1][:2], strict=True):
                    np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)
                if score:
                    np.testing.assert_allclose(out[0][2], out[1][2], atol=2e-12, rtol=2e-12)
                else:
                    self.assertIsNone(out[0][2])
                    self.assertIsNone(out[1][2])
            for s in (None, u):
                size = M if s is None else len(s)
                out = []
                for x in (a, b):
                    tile = np.empty((size, N), np.float32)
                    utils._centeredChunk(x, tile, A["freq"], 0, s)
                    out.append(tile)
                np.testing.assert_array_equal(*out)
        for a, b in ((A, B), (kernels.maskFold(A, 1, 3, 71)[0], kernels.maskFold(B, 1, 3, 71)[0])):
            f0, f1 = np.empty(M, np.float32), np.empty(M, np.float32)
            kernels.estimateFreq(a, f0)
            kernels.estimateFreq(b, f1)
            np.testing.assert_array_equal(f0, f1)
        for x, y in (
            (an, bn),
            (kernels.maskFold(A, 1, 3, 71)[1], kernels.maskFold(B, 1, 3, 71)[1]),
        ):
            np.testing.assert_array_equal(x, y)
        y = (np.arange(N, dtype=np.uint8) % 6).clip(max=5)
        out = []
        for x in (A, B):
            pp = np.zeros_like(p)
            kernels.initP(x, pp, y)
            out.append(pp)
        np.testing.assert_array_equal(*out)

    def test_initialization_cv_bootstrap_and_all_cpu_modes_match(self):
        A, an, M, N = utils.readPlink(self.merged)
        B, bn, _, _ = utils.readPlink(self.paths)
        with patch.object(utils, "_bucketPath", return_value=True):
            C, cn, _, _ = utils.readPlink(self.paths, run={"scratch": self.root})
        data = ((A, an), (B, bn), (C, cn))
        with (
            patch.object(defaults, "INITIALIZATION_MARKERS", 50),
            patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
            patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
        ):
            out = [
                utils.initializeUnsupervised(
                    x, 3, np.random.default_rng(2903), run={"iter": 2, "tole": 0}
                )
                for x, _ in data
            ]
        for cur in out[1:]:
            for x, y in zip(out[0], cur, strict=True):
                np.testing.assert_allclose(x, y, atol=3e-6, rtol=0)
        p, q = out[0]
        for mode in ("joint", "supervised", "projection"):
            y = np.zeros(N, np.uint8) if mode == "supervised" else None
            if y is not None:
                y[:3] = [1, 2, 3]
            out = []
            for x, nrm in data:
                pp, qq = p.copy(), q.copy()
                if mode == "projection":
                    pp.flags.writeable = False
                if y is not None:
                    kernels.superQ(qq, y)
                functions.hybridRun(
                    x,
                    pp,
                    qq,
                    nrm,
                    y,
                    {"iter": 3, "tole": 0, "check": 1, "quiet": True},
                    fixed=mode == "projection",
                )
                if mode == "projection":
                    np.testing.assert_array_equal(pp, p)
                assertValid(pp, qq)
                out.append((pp, qq))
            for cur in out[1:]:
                for x, z in zip(out[0], cur, strict=True):
                    np.testing.assert_allclose(x, z, atol=2e-11, rtol=0)
        out = []
        chrom = utils.bootBlock(self.paths, M, 7)[1]
        for x, _ in data:
            out.append(
                functions.bootRun(
                    x,
                    p,
                    q,
                    None,
                    np.random.default_rng(2904),
                    {"boot": 3, "block": 7, "chrom": chrom, "boot_iter": 2},
                )
            )
        for cur in out[1:]:
            np.testing.assert_allclose(out[0], cur, atol=2e-11, rtol=0)

        p_cv, q_cv = utils.initializeRandom(A, 3, np.random.default_rng(2907))
        with (
            patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
            patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
            redirect_stdout(StringIO()),
        ):
            for hot in (False, True):
                cv_out = [
                    app.cvRun(
                        x,
                        p_cv if hot else None,
                        q_cv if hot else None,
                        nrm,
                        3,
                        np.random.default_rng(2908),
                        {"cv": 3, "iter": 2, "tole": 0, "check": 1, "quiet": True},
                    )
                    for x, nrm in data
                ]
                for cur in cv_out[1:]:
                    for key in ("avg", "std"):
                        np.testing.assert_allclose(cv_out[0][key], cur[key], atol=2e-12, rtol=0)
                    self.assertEqual(cv_out[0]["folds"], cur["folds"])

    def test_cli_writes_global_metadata_and_binds_all_checkpoint_inputs(self):
        out = self.root / "fit"
        args = buildParser().parse_args(
            [
                "--bfile",
                *map(str, self.paths),
                "-k",
                "3",
                "--iter",
                "2",
                "--random-init",
                "--write-info",
                "--checkpoint",
                str(self.root / "saved.ckpt"),
                "--out",
                str(out),
            ]
        )
        with redirect_stdout(StringIO()):
            app.main(args)
        stem = f"{out}.K3.s42"
        p = Path(stem + ".P").read_text().splitlines()
        self.assertEqual(len(p), 140)
        self.assertEqual([line.split()[0] for line in p[1:]], [f"rs{i}" for i in range(139)])
        text = Path(stem + ".log").read_text()
        self.assertIn("(3 files)", text)
        self.assertIn("Memory-mapped packed 2-bit", text)
        with np.load(self.root / "saved.ckpt", allow_pickle=False) as saved:
            self.assertEqual(str(saved["source"]), app.inputKey(args))
        args.resume = args.checkpoint
        args.out = str(self.root / "resumed")
        with redirect_stdout(StringIO()):
            app.main(args)
        with np.load(self.root / "saved.ckpt", allow_pickle=False) as saved:
            self.assertEqual(int(saved["iteration"]), 4)
        args.bfile.reverse()
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "input"):
            app.main(args)

    def test_tiled_em_covers_sample_shards_and_fixed_q_updates(self):
        merged, paths, _ = panel(self.root, M=13, N=4103)
        A, _, _, _ = utils.readPlink(merged)
        B, _, _, _ = utils.readPlink(paths)
        p, q = utils.initializeRandom(A, 3, np.random.default_rng(2909))
        with patch.object(defaults, "EM_TILED_MIN_SAMPLES", 0):
            for fixed in (False, True):
                out = []
                for x in (A, B):
                    pp, t = p.copy(), np.zeros_like(q)
                    if fixed:
                        kernels.stepQ(x, p, q, t)
                    else:
                        kernels.accelP(x, p, pp, q, t)
                    out.append((pp, t))
                for a, b in zip(*out, strict=True):
                    np.testing.assert_allclose(a, b, atol=2e-12, rtol=2e-12)


### Exercise real resident and streamed CUDA kernels on identical input rows
class PlinkFilesCudaTest(unittest.TestCase):
    def test_resident_single_buffer_and_svd_transfers_use_source_views(self):
        with cudaSession() as cp, tempfile.TemporaryDirectory() as dr:
            merged, paths, _ = panel(Path(dr), N=269)
            A = utils.readPlink(merged)[0]["data"]
            G = utils.readPlink(paths)[0]
            L = np.random.default_rng(2908).random((31, 17, 3), dtype=np.float32)
            for src in (A, G["data"], L):
                with (
                    self.subTest(layout=type(src).__name__),
                    patch.object(cp, "asarray", side_effect=AssertionError("staged input")),
                    patch.object(plink, "takeRows", side_effect=AssertionError("gather")),
                ):
                    B = gpu._deviceData(cp, src)
                np.testing.assert_array_equal(B.get(), A if src is G["data"] else src)
                del B
            B = cp.empty((17, A.shape[1]), cp.uint8)
            T = gpu._svdTiles(cp, np, G, G["freq"], 5, 17 * 4 * 269)
            ref = np.empty((139, 269), np.float32)
            utils._centeredChunk(G, ref, G["freq"], 0)
            with patch.object(plink, "takeRows", side_effect=AssertionError("gather")):
                for _ in range(3):
                    for b, e, _, tile in gpu._deviceTiles(B, G["data"], 17):
                        np.testing.assert_array_equal(tile.get(), A[b:e])
                for b, e, tile in gpu._svdRows(T):
                    np.testing.assert_allclose(tile.get(), ref[b:e], atol=3e-7, rtol=0)
                for b, e in ((68, 85), (138, 139), (139, 139)):
                    gpu._setDevice(B[: e - b], G["data"], b)
                    np.testing.assert_array_equal(B[: e - b].get(), A[b:e])
            del B, T

    def test_partitioned_async_tiles_copy_directly_across_rotations_and_tails(self):
        with cudaSession() as cp, tempfile.TemporaryDirectory() as dr:
            merged, paths, _ = panel(Path(dr), N=269)
            A = utils.readPlink(merged)[0]["data"]
            G = utils.readPlink(paths)[0]
            before = tuple(x.tobytes() for x in G["data"]["parts"])
            P, Q = utils.initializeRandom(G, 5, np.random.default_rng(2907))
            D = gpu._streamedBackend(
                cp, np, G, P, Q, max_bytes=17 * A.shape[1], exact=True, prefetch=True, mixed=True
            )
            self.assertTrue(D["async_tiles"])
            gc.collect()
            used = cp.get_default_memory_pool().used_bytes()
            with ThreadPoolExecutor(max_workers=2) as pool:
                D["copy_pool"] = pool
                for n in (1, 3):
                    for start in (0, 17, 68, 136, 139, 0):
                        with (
                            self.subTest(threads=n, start=start),
                            patch.dict("os.environ", {"OMP_NUM_THREADS": str(n)}),
                            patch.object(plink, "takeRows", side_effect=AssertionError("gather")),
                        ):
                            seen = []
                            for b, e, m, B in gpu._asyncDeviceTiles(D, start):
                                np.testing.assert_array_equal(B.get(), A[b:e])
                                self.assertEqual(m, e - b)
                                seen.append(b)
                            self.assertEqual(seen, list(range(start, len(A), 17)))
                self.assertEqual(cp.get_default_memory_pool().used_bytes(), used)
            self.assertEqual(tuple(x.tobytes() for x in G["data"]["parts"]), before)
            del D

    def test_resident_streamed_and_bootstrap_paths_match_merged(self):
        with cudaSession(), tempfile.TemporaryDirectory() as dr:
            merged, paths, _ = panel(Path(dr), N=269)
            A, an, _, N = utils.readPlink(merged)
            B, bn, _, _ = utils.readPlink(paths)
            with patch.object(utils, "_bucketPath", return_value=True):
                C, cn, _, _ = utils.readPlink(paths, run={"scratch": dr})
            data = ((A, an), (B, bn), (C, cn))
            select = gpu._selectBackend
            for k in (3, 5, 17):
                p, q = utils.initializeRandom(A, k, np.random.default_rng(2905))
                for streamed in (False, True):

                    def backend(cp, np, G, P, Q, run, gl=False, fixed=False, y=None):
                        if not streamed:
                            return select(cp, np, G, P, Q, run, gl=gl, fixed=fixed, y=y)
                        D = gpu._streamedBackend(
                            cp,
                            np,
                            G,
                            P,
                            Q,
                            max_bytes=17 * plink.layout(G["data"])[0][1],
                            exact=True,
                            prefetch=True,
                            fixed=fixed,
                            mixed=True,
                        )
                        return gpu._prepareOptimizer(D, y, fixed)

                    for mode in ("joint", "supervised", "projection"):
                        out = []
                        y = np.zeros(N, np.uint8) if mode == "supervised" else None
                        if y is not None:
                            y[:k] = np.arange(1, k + 1)
                        for x, nrm in data:
                            pp, qq = p.copy(), q.copy()
                            if mode == "projection":
                                pp.flags.writeable = False
                            if y is not None:
                                kernels.superQ(qq, y)
                            with patch.object(gpu, "_selectBackend", side_effect=backend):
                                gpu.sqpRun(
                                    x,
                                    pp,
                                    qq,
                                    nrm,
                                    y,
                                    {"iter": 4, "tole": 0, "quiet": True, "check": 1},
                                    fixed=mode == "projection",
                                )
                            if mode == "projection":
                                np.testing.assert_array_equal(pp, p)
                            out.append((pp, qq))
                        for cur in out[1:]:
                            for x, z in zip(out[0], cur, strict=True):
                                np.testing.assert_allclose(x, z, atol=3e-10, rtol=0)
                for cap in ({}, {"boot_bytes": 17 * A["data"].shape[1]}):
                    out = [
                        functions.bootRun(
                            x,
                            p,
                            q,
                            None,
                            np.random.default_rng(2906),
                            {"gpu": True, "boot": 2, "block": 7, "boot_iter": 1, **cap},
                        )
                        for x, _ in data
                    ]
                    for cur in out[1:]:
                        np.testing.assert_allclose(out[0], cur, atol=3e-10, rtol=0)

    def test_device_initialization_and_cv_restore_all_mapped_parts(self):
        with cudaSession(), tempfile.TemporaryDirectory() as dr:
            merged, paths, _ = panel(Path(dr), N=269)
            A, an, _, _ = utils.readPlink(merged)
            B, bn, _, _ = utils.readPlink(paths)
            with (
                patch.object(defaults, "INITIALIZATION_MARKERS", 50),
                patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
                patch.object(defaults, "ALS_MAX_ITERATIONS", 3),
                redirect_stdout(StringIO()),
            ):
                for cap in (0, defaults.GPU_SVD_WORKSPACE_BYTES):
                    with patch.object(defaults, "GPU_SVD_WORKSPACE_BYTES", cap):
                        out = [
                            gpu.initializeUnsupervised(
                                x, 3, np.random.default_rng(2910), run={"iter": 2, "tole": 0}
                            )
                            for x in (A, B)
                        ]
                    for a, b in zip(*out, strict=True):
                        np.testing.assert_allclose(a, b, atol=3e-6, rtol=0)
                p, q = out[0]
                out = [
                    app.cvRun(
                        x,
                        p,
                        q,
                        nrm,
                        3,
                        np.random.default_rng(2911),
                        {"cv": 3, "gpu": True, "iter": 4, "tole": 0, "check": 1},
                    )
                    for x, nrm in ((A, an), (B, bn))
                ]
                for key in ("avg", "std"):
                    np.testing.assert_allclose(out[0][key], out[1][key], atol=2e-12, rtol=0)
                self.assertEqual(out[0]["folds"], out[1]["folds"])

    def test_mapped_stream_skips_random_on_multipage_rows_and_parallel_take_rows(self):
        # Multi-page rows skip MADV_RANDOM so intra-row kernel readahead stays intact
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            wide_pth = root / "wide.bin"
            wide_data = np.arange(32 * 8192, dtype=np.uint8).reshape(32, 8192)
            wide_data.tofile(wide_pth)
            mm_wide = np.memmap(wide_pth, mode="r", dtype=np.uint8, shape=(32, 8192))
            narrow_pth = root / "narrow.bin"
            narrow_data = np.arange(32 * 256, dtype=np.uint8).reshape(32, 256)
            narrow_data.tofile(narrow_pth)
            mm_narrow = np.memmap(narrow_pth, mode="r", dtype=np.uint8, shape=(32, 256))
            try:
                seen_wide, seen_narrow = [], []
                with (
                    patch.object(
                        mm_wide, "_mmap", SimpleNamespace(madvise=lambda v: seen_wide.append(v))
                    ),
                    patch.object(
                        mm_narrow, "_mmap", SimpleNamespace(madvise=lambda v: seen_narrow.append(v))
                    ),
                    patch.object(
                        plink,
                        "mmap",
                        SimpleNamespace(
                            MADV_RANDOM=1, MADV_SEQUENTIAL=2, MADV_NORMAL=0, PAGESIZE=4096
                        ),
                    ),
                ):
                    with plink.mappedStream(mm_wide, np, random=True):
                        pass
                    with plink.mappedStream(mm_narrow, np, random=True):
                        pass
                self.assertEqual(seen_wide, [])
                self.assertEqual(seen_narrow, [1, 0])

                # Parallel mapped gather matches numpy indexing for sorted and unsorted rows
                idx_s = np.arange(0, 32, 2, dtype=np.uint32)
                idx_u = np.array([31, 0, 17, 5, 29, 3, 19, 11], dtype=np.uint32)
                out_s = np.empty((len(idx_s), 8192), dtype=np.uint8)
                out_u = np.empty((len(idx_u), 8192), dtype=np.uint8)
                with patch.object(plink, "_gatherWorkers", return_value=2):
                    plink._takeMappedParallel(((mm_wide, idx_s, out_s),), np, sorted_idx=True)
                    plink._takeMappedParallel(((mm_wide, idx_u, out_u),), np, sorted_idx=False)
                np.testing.assert_array_equal(out_s, wide_data[idx_s])
                np.testing.assert_array_equal(out_u, wide_data[idx_u])
                # parallel=False suppresses nested parallel gathers on readonly memmaps
                out_seq = np.empty((len(idx_s), 8192), dtype=np.uint8)
                with (
                    patch.object(plink, "_useParallelGather", return_value=True),
                    patch.object(
                        plink, "_takeMappedParallel", side_effect=AssertionError("nested pool")
                    ),
                ):
                    plink.takeRows(mm_wide, idx_s, out=out_seq, parallel=False)
                np.testing.assert_array_equal(out_seq, wide_data[idx_s])
            finally:
                mm_wide._mmap.close()
                mm_narrow._mmap.close()

    def test_take_rows_validates_shape_overlap_and_gather_workers(self):
        from fastmixture2 import shared

        X = np.arange(160, dtype=np.uint8).reshape(32, 5)
        idx = np.arange(0, 20, 2, dtype=np.uint32)
        # Mismatched and broadcastable output shapes must raise rather than silently corrupt
        for bad_shape in ((10, 4), (10, 1), (9, 5)):
            with self.assertRaises(ValueError):
                plink.takeRows(X, idx, out=np.empty(bad_shape, dtype=np.uint8))
        # In-place overlapping output must produce the exact same result as a fresh buffer
        X_copy = X.copy()
        expected = X[idx].copy()
        plink.takeRows(X_copy, idx, out=X_copy[1:11])
        np.testing.assert_array_equal(X_copy[1:11], expected)
        # _gatherWorkers respects runtime shared.setThreads rather than OMP_NUM_THREADS max
        old = shared.getThreads()
        try:
            shared.setThreads(1)
            with patch.dict("os.environ", {"OMP_NUM_THREADS": "8"}):
                self.assertEqual(plink._gatherWorkers(1024), 1)
        finally:
            shared.setThreads(old)
