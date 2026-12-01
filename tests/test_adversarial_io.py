"""Regression tests for adversarial io."""

__author__ = "Jonas Meisner"

import json
import os
import shutil
import tempfile
import unittest
import weakref
import zipfile
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import _unpack, packGenotypes, writeBeagle, writePlink

from fastmixture2 import defaults, em, functions, gpu, kernels, shared, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Write one valid small Beagle source
def _writeBeagle(pth, M=4):
    writeBeagle(pth, np.tile([0.8, 0.1, 0.1], (M, 3, 1)))


### Simulate a locked rollback file during output-transaction cleanup
def _failRollbackUnlink(unlink):
    def wrapped(pth):
        if os.fspath(pth).endswith(".rollback"):
            raise PermissionError("busy")
        unlink(pth)

    return wrapped


### Check scratch placement without writing large files
class ScratchTest(unittest.TestCase):
    def setUp(self):
        self.mountKind = utils._scratchKind
        self.temporary = tempfile.TemporaryFile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.dirs = {}
        for name in ("configured", "slurm", "analysis", "cwd", "system", "home"):
            dr = self.root / name
            dr.mkdir()
            self.dirs[name] = str(dr)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {}, clear=True))
        stack.enter_context(patch.object(utils.os, "getcwd", return_value=self.dirs["cwd"]))
        stack.enter_context(
            patch.object(utils.os.path, "expanduser", return_value=self.dirs["home"])
        )
        stack.enter_context(
            patch.object(utils.tempfile, "gettempdir", return_value=self.dirs["system"])
        )
        self.kind = stack.enter_context(patch.object(utils, "_scratchKind", return_value="ext4"))
        self.space = stack.enter_context(
            patch.object(utils.shutil, "disk_usage", return_value=SimpleNamespace(free=1 << 40))
        )
        self.create = stack.enter_context(
            patch.object(utils.tempfile, "TemporaryFile", wraps=self.temporary)
        )

    def test_configured_scratch_and_capacity_fallback_preserve_cleanup(self):
        os.environ.update(TMPDIR=self.dirs["configured"], SLURM_TMPDIR=self.dirs["slurm"])
        for count, name in enumerate(("configured", "slurm", "analysis")):
            full = {self.dirs[k] for k in ("configured", "slurm")[:count]}
            self.space.side_effect = lambda p: SimpleNamespace(free=0 if p in full else 1 << 40)
            with (
                self.subTest(directory=name),
                utils._scratchFile(1 << 30, {"scratch": self.dirs["analysis"]}) as out,
            ):
                out.write(b"scratch")
                out.seek(0)
                self.assertEqual(out.read(), b"scratch")
                self.assertEqual(self.create.call_args.kwargs["dir"], self.dirs[name])
            self.assertTrue(out.closed)
            self.assertTrue(all(not list(Path(p).iterdir()) for p in self.dirs.values()))

    def test_bucket_and_large_ram_backed_scratch_are_skipped(self):
        os.environ.update(TMPDIR=self.dirs["configured"], SLURM_TMPDIR=self.dirs["slurm"])
        for bucket in (
            "fuse.gcsfuse bucket",
            "fuse dxfuse",
            "fuse mountpoint-s3",
            "fuse mount-s3",
            "fuse juicefs",
            "fuse.juicefs volume",
        ):
            for ram in ("tmpfs tmpfs", "ramfs ramfs"):
                self.kind.side_effect = lambda p, *_: {
                    self.dirs["configured"]: bucket,
                    self.dirs["slurm"]: ram,
                }.get(p, "ext4 disk")
                for size, name in ((1 << 30, "analysis"), (None, "analysis"), (0, "slurm")):
                    with (
                        self.subTest(bucket=bucket, ram=ram, size=size),
                        utils._scratchFile(size, {"scratch": self.dirs["analysis"]}),
                    ):
                        self.assertEqual(self.create.call_args.kwargs["dir"], self.dirs[name])

    def test_creation_failure_uses_the_next_directory(self):
        os.environ["TMPDIR"] = self.dirs["configured"]

        def openFile(*args, **kw):
            if kw["dir"] == self.dirs["configured"]:
                raise PermissionError("read-only scratch")
            return self.temporary(*args, **kw)

        self.create.side_effect = openFile
        with utils._scratchFile(1024, {"scratch": self.dirs["analysis"]}):
            self.assertEqual(self.create.call_args.kwargs["dir"], self.dirs["analysis"])
        self.assertEqual(os.environ["TMPDIR"], self.dirs["configured"])

    def test_cached_bucket_tempdir_still_allows_local_scratch(self):
        os.environ["TMPDIR"] = self.dirs["configured"]
        local = os.path.realpath("/tmp")
        self.kind.side_effect = lambda p, *_: "ext4" if p == local else "fuse.gcsfuse"

        def openFile(*args, **kw):
            self.assertEqual(kw["dir"], local)
            return self.temporary(dir=self.dirs["system"])

        self.create.side_effect = openFile
        with (
            patch.object(utils.tempfile, "gettempdir", return_value=self.dirs["configured"]),
            utils._scratchFile(1 << 30, {"scratch": self.dirs["analysis"]}) as out,
        ):
            out.write(b"scratch")
            out.seek(0)
            self.assertEqual(out.read(), b"scratch")
        self.create.assert_called_once()
        self.assertTrue(out.closed)

    def test_split_panels_check_the_combined_capacity_before_copying(self):
        os.environ["TMPDIR"] = self.dirs["configured"]
        self.space.side_effect = lambda p: SimpleNamespace(
            free=(64 << 20) + 29 * 8 if p == self.dirs["configured"] else 1 << 40
        )
        G = packGenotypes(np.ones((29, 87), np.uint8))
        A, C = utils._sampleData(
            G,
            np.arange(29, dtype=np.uint32),
            np.arange(31, dtype=np.uint32),
            np.arange(31, 87, dtype=np.uint32),
            128,
            {"scratch": self.dirs["analysis"]},
        )
        self.assertTrue(
            all(c.kwargs["dir"] == self.dirs["analysis"] for c in self.create.call_args_list)
        )
        np.testing.assert_array_equal(_unpack(A), 1)
        np.testing.assert_array_equal(_unpack(C), 1)

    def test_scratch_fallback_probing_and_home_recovery(self):
        for configured in (False, True):
            os.environ["TMPDIR"] = self.dirs["configured"] if configured else ""
            name = "configured" if configured else "analysis"
            with (
                self.subTest(configured=configured),
                patch.object(
                    utils.os, "getcwd", side_effect=AssertionError("working directory probe")
                ),
                patch.object(
                    utils.tempfile, "gettempdir", side_effect=AssertionError("system temp probe")
                ),
                utils._scratchFile(1024, {"scratch": self.dirs["analysis"]}),
            ):
                self.assertEqual(self.create.call_args.kwargs["dir"], self.dirs[name])

        os.environ["TMPDIR"] = ""
        self.space.side_effect = lambda p: SimpleNamespace(
            free=1 << 40 if p == self.dirs["home"] else 0
        )
        with (
            patch.object(
                utils.os, "getcwd", side_effect=FileNotFoundError("working directory removed")
            ),
            patch.object(utils.tempfile, "gettempdir", side_effect=OSError("no system temp")),
            utils._scratchFile(1024),
        ):
            self.assertEqual(self.create.call_args.kwargs["dir"], self.dirs["home"])

    def test_scratch_failures_avoid_leaks_and_close_files(self):
        self.space.return_value.free = 0
        with self.assertRaisesRegex(OSError, "No usable scratch storage.*GiB.*insufficient space"):
            utils._scratchFile(1 << 30, {"scratch": self.dirs["analysis"]})
        self.create.assert_not_called()

        self.space.return_value.free = 1 << 40
        files = []

        def openFile(*args, **kw):
            out = self.temporary(*args, **kw)
            files.append(out)
            return out

        self.create.side_effect = openFile

        def fail(*args):
            raise RuntimeError("report failed")

        with self.assertRaisesRegex(RuntimeError, "report failed"):
            utils._scratchFile(1024, {"log": fail})
        self.assertTrue(files[0].closed)

    def test_scratch_details_use_only_the_selected_log_callback(self):
        src = self.root / "panel"
        writePlink(src, np.ones((7, 13), np.uint8))
        self.kind.side_effect = lambda p, *_: "fuse dxfuse" if p.endswith(".bed") else "ext4 disk"
        for mode in ("main", "override", "disabled"):
            lines, other = [], []
            run = {"log": lines.append}
            if mode != "main":
                run["scratch_log"] = other.append if mode == "override" else None
            with self.subTest(mode=mode), patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0):
                G, _, _, _ = utils.readPlink(src, run=run)
            self.assertEqual(len(lines), 2 * int(mode == "main"))
            self.assertEqual(len(other), 2 * int(mode == "override"))
            if mode != "disabled":
                self.assertTrue((lines + other)[0].startswith(f"Scratch: {self.dirs['cwd']} | "))
                self.assertEqual((lines + other)[-1], "Input cache: local packed BED rows")
            del G

    def test_cli_keeps_scratch_and_initialization_summaries_in_log(self):
        src, out = self.root / "input", Path(self.dirs["analysis"]) / "fit"
        writePlink(src, np.random.default_rng(83).integers(0, 3, (139, 87), dtype=np.uint8))
        os.environ["TMPDIR"] = self.dirs["configured"]
        self.kind.side_effect = lambda p, *_: (
            "fuse.gcsfuse" if p == self.dirs["configured"] else "ext4"
        )
        console = StringIO()
        args = buildParser().parse_args(
            ["--bfile", str(src), "--K", "3", "--iter", "1", "--out", str(out)]
        )
        with (
            patch.object(defaults, "INITIALIZATION_MARKERS", 43),
            patch.object(defaults, "INITIALIZATION_SAMPLES", 31),
            patch.object(defaults, "SVD_WORKSPACE_BYTES", 512),
            patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
            patch.object(defaults, "ALS_MAX_ITERATIONS", 2),
            redirect_stdout(console),
        ):
            app.main(args)
        self.assertEqual(self.create.call_count, 2)
        self.assertTrue(
            all(c.kwargs["dir"] == self.dirs["analysis"] for c in self.create.call_args_list)
        )
        text = console.getvalue()
        log = Path(f"{out}.K3.s42.log").read_text()
        for name in (
            "Allele frequencies",
            "SVD setup",
            "SVD range",
            "SVD passes:",
            "SVD factors",
            "ALS iterations:",
            "Subset copy:",
            "Subset SQP",
            "Sample projection",
            "Full-marker projection",
        ):
            self.assertNotIn(name, text)
        for name in (
            "Allele frequencies",
            "SVD setup",
            "SVD range",
            "SVD factors",
            "ALS",
            "Subset SQP",
            "Sample projection",
            "Full-marker projection",
        ):
            self.assertNotIn(f"\t{name}", log.splitlines())
        for name in ("SVD passes:", "ALS:", "Subset copy:", "Subset SQP:", "Sample projection:"):
            self.assertNotIn(name, log)
        self.assertIn("SVD/ALS and subset refinement.", text)
        self.assertIn("SVD/ALS and subset refinement:", log)
        self.assertIn("Subset refinement: 43 SNPs", log)
        self.assertNotIn("Scratch:", text)
        self.assertIn(f"Scratch: {self.dirs['analysis']}", log)
        self.assertEqual(log.count("ALS iterations:"), 1)
        self.assertNotIn("ALS complete", log)
        self.assertEqual(sorted(p.suffix for p in out.parent.iterdir()), [".P", ".Q", ".log"])

    def test_beagle_metadata_and_likelihood_streams_avoid_ram_backed_scratch(self):
        src, out = self.root / "input.beagle.gz", Path(self.dirs["analysis"]) / "fit"
        _writeBeagle(src)
        os.environ["TMPDIR"] = self.dirs["configured"]
        self.kind.side_effect = lambda p, *_: "tmpfs" if p == self.dirs["configured"] else "ext4"
        args = buildParser().parse_args(
            ["--beagle", str(src), "--K", "1", "--iter", "1", "--write-info", "--out", str(out)]
        )
        console = StringIO()
        with redirect_stdout(console):
            app.main(args)
        self.assertEqual(self.create.call_count, 2)
        self.assertTrue(
            all(c.kwargs["dir"] == self.dirs["analysis"] for c in self.create.call_args_list)
        )
        self.assertEqual(sorted(p.suffix for p in out.parent.iterdir()), [".P", ".Q", ".log"])
        self.assertNotIn("Scratch:", console.getvalue())
        self.assertNotIn("Allele frequencies", console.getvalue())
        log = Path(f"{out}.K1.s42.log").read_text()
        self.assertIn("Scratch:", log)
        self.assertNotIn("\tAllele frequencies", log.splitlines())
        self.assertIn("Pooled-frequency initialization:", log)

    def test_mount_detection_uses_nested_boundaries_and_escaped_paths(self):
        text = (
            "1 0 0:1 / / rw - ext4 disk rw\n"
            "2 1 0:2 / /work\\040space rw - fuse.gcsfuse bucket rw\n"
            "3 2 0:3 / /work\\040space/local rw - xfs disk rw\n"
            "4 1 0:4 / /ukb rw - fuse DXFuse rw\n"
            "5 1 0:5 / /aws rw - fuse mountpoint-s3 rw\n"
            "6 1 0:6 / /ram rw - tmpfs tmpfs rw\n"
            "7 1 0:7 / /juice rw - fuse juicefs rw\n"
        )
        for path, kind in (
            ("/work space/run", "fuse.gcsfuse bucket"),
            ("/work space/local/job", "xfs disk"),
            ("/work spaces", "ext4 disk"),
            ("/ukb/run", "fuse dxfuse"),
            ("/aws/run", "fuse mountpoint-s3"),
            ("/ram/run", "tmpfs tmpfs"),
            ("/juice/run", "fuse juicefs"),
        ):
            with self.subTest(path=path), patch("builtins.open", return_value=StringIO(text)):
                self.assertEqual(self.mountKind(path), kind)

    def test_bucket_bed_rows_are_cached_once_in_order_for_every_consumer(self):
        src = self.root / "bucket"
        src.mkdir()
        g = np.random.default_rng(73).integers(0, 3, (139, 53), dtype=np.uint8)
        g[::7, ::9] = 9
        g[2], g[:, 3] = 9, 9
        obs = g != 9
        freq = np.full(len(g), -1.0, np.float32)
        np.divide(
            np.where(obs, g, 0).sum(axis=1),
            2 * obs.sum(axis=1),
            out=freq,
            where=obs.sum(axis=1) > 0,
        )
        merged = src / "merged"
        writePlink(merged, g)
        paths = [src / "chr1", src / "chr2"]
        for p, x in zip(paths, (g[:67], g[67:]), strict=True):
            writePlink(p, x)
        os.environ["TMPDIR"] = self.dirs["configured"]
        original = {p: p.with_suffix(".bed").read_bytes() for p in (merged, *paths)}
        memmap = np.memmap

        def mapping(pth, *args, **kw):
            if isinstance(pth, (str, os.PathLike)) and str(pth).startswith(str(src)):
                raise AssertionError("Mapped bucket input")
            return memmap(pth, *args, **kw)

        for kind, limit in (("fuse.gcsfuse bucket", 64 << 20), ("fuse dxfuse", 21)):
            self.kind.side_effect = lambda p, *_: (
                kind if p.startswith(str(src)) or p == self.dirs["configured"] else "ext4 disk"
            )
            for pfx in ((merged,), paths):
                lines, console = [], StringIO()
                with (
                    self.subTest(kind=kind, parts=len(pfx)),
                    patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0),
                    patch.object(defaults, "INPUT_COPY_BYTES", limit),
                    patch.object(np, "memmap", side_effect=mapping),
                    patch.object(
                        shared, "inspectPackedRows", wraps=shared.inspectPackedRows
                    ) as count,
                    redirect_stdout(console),
                ):
                    G, nrm, M, N = utils.readPlink(
                        pfx, run={"log": lines.append, "scratch": self.dirs["analysis"]}
                    )
                self.assertEqual((M, N), g.shape)
                self.assertGreaterEqual(count.call_count, len(pfx))
                self.assertTrue(all(c.args[0].nbytes <= limit for c in count.call_args_list))
                self.assertEqual(
                    sum(c.args[0].nbytes for c in count.call_args_list),
                    g.shape[0] * ((g.shape[1] + 3) // 4),
                )
                self.assertTrue(kernels.isMemoryMapped(G))
                self.assertEqual(G["staged"], tuple(str(p.with_suffix(".bed")) for p in pfx))
                self.assertFalse(G["data"].flags.writeable)
                self.assertIsNone(G["data"].base.filename)
                self.assertEqual(self.create.call_args.kwargs["dir"], self.dirs["analysis"])
                self.assertEqual(lines[-1], "Input cache: local packed BED rows")
                self.assertEqual(console.getvalue(), "")
                np.testing.assert_array_equal(_unpack(G), g)
                np.testing.assert_array_equal(nrm, 2 * np.sum(g != 9, axis=0))
                np.testing.assert_array_equal(G["freq"], freq)
                before = G["data"].copy()
                pfx[0].with_suffix(".bed").write_bytes(
                    original[pfx[0]][:3] + b"\x55" * (len(original[pfx[0]]) - 3)
                )
                np.testing.assert_array_equal(G["data"], before)
                pfx[0].with_suffix(".bed").write_bytes(original[pfx[0]])
                ref = weakref.ref(G["data"])
                view = kernels.foldView(G, 1, 3, 71)
                del G
                self.assertIsNotNone(ref())
                del view
                self.assertIsNone(ref())
        self.assertTrue(all(not list(Path(p).iterdir()) for p in self.dirs.values()))

    def test_bucket_cache_capacity_is_checked_before_payload_reads(self):
        pfx = self.root / "panel"
        writePlink(pfx, np.ones((7, 13), np.uint8))
        src, cache = self.root / "panel.beagle.gz", self.root / "panel.gl.npy"
        _writeBeagle(src)
        utils.readBeagle(src, cache)
        self.kind.side_effect = lambda p, *_: "fuse dxfuse" if p.endswith(".bed") else "ext4 disk"
        self.space.return_value = SimpleNamespace(free=0)
        with (
            patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0),
            patch.object(shared, "inspectPackedRows", side_effect=AssertionError("Scanned input")),
            self.assertRaisesRegex(OSError, "No usable scratch storage.*insufficient space"),
        ):
            utils.readPlink(pfx, run={"scratch": self.dirs["analysis"]})
        self.create.assert_not_called()
        with (
            patch.object(utils, "_bucketPath", side_effect=lambda p, *_: str(p) == str(cache)),
            patch.object(utils, "_writeBeagleData", side_effect=AssertionError("Reparsed")),
            self.assertRaisesRegex(OSError, "No usable scratch storage.*insufficient space"),
        ):
            utils.readBeagle(src, cache, run={"scratch": self.dirs["analysis"]})
        self.create.assert_not_called()
        M, N = 1_000_000, 535_662
        L = (N + 3) // 4
        with patch.object(utils, "_scratchFile", side_effect=OSError("No local space")) as cache:
            with self.assertRaisesRegex(OSError, "No local space"):
                utils._localPlink((pfx,), (M * L,), N, None)
        self.assertEqual(cache.call_args.args[0], M * L)
        self.assertGreater(cache.call_args.args[0], 2**31)
        self.assertGreaterEqual(cache.call_args.kwargs["reserve"], 50_000 * L + (1 << 30))

    def test_bucket_input_subset_reserve_follows_cli_mode(self):
        M, N = 7, 13
        pfx, pth, yth = (self.root / name for name in ("panel", "ref.P", "labels.txt"))
        writePlink(pfx, np.random.default_rng(83).integers(0, 3, (M, N), dtype=np.uint8))
        np.savetxt(pth, np.tile([0.3, 0.7], (M, 1)))
        np.savetxt(yth, np.arange(N) % 3, fmt="%d")
        self.kind.side_effect = lambda p, *_: "fuse dxfuse" if p.endswith(".bed") else "ext4"
        self.space.return_value = SimpleNamespace(free=(64 << 20) + 2 * M * ((N + 3) // 4))
        parser = buildParser()
        for ks, opt, subset in (
            (["2"], ["--projection", str(pth)], False),
            (["2"], ["--supervised", str(yth)], False),
            (["2"], ["--random-init"], False),
            (["1"], [], False),
            (["1", "2"], [], True),
            (["2"], ["--random-init", "--restarts", "1"], True),
        ):
            out = self.root / "fit"
            args = parser.parse_args(
                ["--bfile", str(pfx), "--out", str(out), "--iter", "1", "--K", *ks, *opt]
            )
            with (
                self.subTest(ks=ks, opt=opt),
                patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0),
                patch.object(defaults, "INITIALIZATION_MARKERS", 5),
                redirect_stdout(StringIO()),
            ):
                n = self.create.call_count
                if subset:
                    with self.assertRaisesRegex(OSError, "No usable scratch storage"):
                        app.main(args)
                    self.assertEqual(self.create.call_count, n)
                else:
                    app.main(args)
                    self.assertEqual(self.create.call_count, n + 1)

    def test_bucket_likelihood_caches_preserve_headers_triplets_and_cleanup(self):
        src, cache = self.root / "panel.beagle.gz", self.root / "panel.gl.npy"
        L = np.tile(np.array([[[1, 0, 0], [1e-30, 0.25, 0.75], [0, 0, 1]]]), (4, 1, 1))
        writeBeagle(src, L)
        G, _, _, _, _ = utils.readBeagle(src, cache)
        expected = G["data"].copy()
        del G
        memmap = np.memmap

        class Mapped(memmap):
            def __new__(cls, pth, *args, **kw):
                if isinstance(pth, (str, os.PathLike)) and str(pth) == str(cache):
                    raise AssertionError("Mapped bucket likelihood cache")
                return super().__new__(cls, pth, *args, **kw)

        with patch.object(utils, "_bucketPath", side_effect=lambda p, *_: str(p) == str(cache)):
            for version in (None, (1, 0), (2, 0), (3, 0)):
                if version is None:
                    cache.unlink()
                    Path(f"{cache}.json").unlink()
                else:
                    with open(cache, "wb") as out:
                        np.lib.format.write_array(
                            out, expected, version=version, allow_pickle=False
                        )
                    utils._writeLikelihoodMeta(
                        cache, {**utils._beagleKey(src), "markers": 4, "samples": 3}
                    )
                lines = []
                with (
                    self.subTest(version=version),
                    patch.object(defaults, "INPUT_COPY_BYTES", 19),
                    patch.object(np, "memmap", Mapped),
                    patch.object(np, "empty", wraps=np.empty) as alloc,
                    patch.object(utils, "_localLikelihoods", wraps=utils._localLikelihoods) as copy,
                    patch.object(utils, "_copyTemp", wraps=utils._copyTemp) as upload,
                    patch.object(utils, "_writeBeagleData", wraps=utils._writeBeagleData) as parse,
                    redirect_stdout(StringIO()) as console,
                ):
                    G, _, M, N, cached = utils.readBeagle(
                        src, cache, run={"scratch": self.dirs["analysis"], "log": lines.append}
                    )
                self.assertEqual(cached, version is not None)
                self.assertEqual(parse.call_count, int(version is None))
                self.assertEqual((M, N), (4, 3))
                self.assertEqual(copy.call_count, int(cached))
                self.assertEqual(upload.call_count, int(not cached))
                buffers = [c for c in alloc.call_args_list if c.args[1:] == (np.uint8,)]
                self.assertEqual(bool(buffers), cached)
                self.assertTrue(all(np.prod(c.args[0]) <= 19 for c in buffers))
                self.assertEqual(console.getvalue(), "")
                self.assertEqual(lines[-1], "Input cache: local float32 likelihoods")
                self.assertEqual(G["staged"], (str(cache),))
                self.assertIsNone(G["data"].base.filename)
                self.assertFalse(G["data"].flags.writeable)
                np.testing.assert_array_equal(G["data"], expected)
                ref = weakref.ref(G["data"])
                view = kernels.foldView(G, 1, 3, 71)
                del G
                self.assertIsNotNone(ref())
                del view
                self.assertIsNone(ref())
        self.assertFalse(list(Path(self.dirs["analysis"]).iterdir()))

    def test_incomplete_bucket_copies_are_closed_without_decoding(self):
        pfx = self.root / "panel"
        writePlink(pfx, np.ones((7, 13), np.uint8))
        src, cache = self.root / "panel.beagle.gz", self.root / "panel.gl.npy"
        _writeBeagle(src)
        utils.readBeagle(src, cache)
        files = []

        def temporary(*args, **kw):
            out = self.temporary(*args, **kw)
            files.append(out)
            proxy = MagicMock(wraps=out)
            proxy.__enter__.return_value = proxy
            proxy.__exit__.side_effect = out.__exit__

            wrote = False

            def write(x):
                nonlocal wrote
                if wrote:
                    return 0
                wrote = True
                out.write(memoryview(x).cast("B")[:1])
                if fail:
                    raise OSError("Copy failed")
                return 1

            proxy.write.side_effect = write
            return proxy

        self.create.side_effect = temporary
        for fail in (False, True):
            for gl in (False, True):
                with (
                    self.subTest(error=fail, likelihoods=gl),
                    patch.object(
                        utils,
                        "_bucketPath",
                        side_effect=lambda p, *_: str(p).endswith(".bed") or str(p) == str(cache),
                    ),
                    patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0),
                    patch.object(
                        shared,
                        "inspectPackedRows",
                        side_effect=AssertionError("Decoded partial cache"),
                    ),
                    patch.object(
                        np.lib.format,
                        "read_magic",
                        side_effect=AssertionError("Parsed partial cache"),
                    ),
                    self.assertRaisesRegex(OSError, "Copy failed|Incomplete local .* copy"),
                ):
                    if gl:
                        utils.readBeagle(src, cache, run={"scratch": self.dirs["analysis"]})
                    else:
                        utils.readPlink(pfx, run={"scratch": self.dirs["analysis"]})
                self.assertTrue(files[-1].closed)
        self.assertTrue(all(not list(Path(p).iterdir()) for p in self.dirs.values()))


### Check source identity and private snapshots without a cloud filesystem
class InputIntegrityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.root / "panel"
        self.g = np.tile(np.array([0, 1, 2], np.uint8), (13, 3))
        writePlink(self.src, self.g)
        self.args = buildParser().parse_args(["--bfile", str(self.src), "--K", "1"])

    def test_file_identity_batches_refresh_the_mount_table_once(self):
        with patch.object(utils, "_mountTable", wraps=utils._mountTable) as mounts:
            paths = app._inputPaths(self.args)
            key = json.loads(app.inputKey(self.args))
            mounts.assert_called_once()
            utils.checkFiles(zip(paths, key, strict=True), "Inputs changed")
            self.assertEqual(mounts.call_count, 2)

    def test_mount_table_uses_the_visible_filesystem_in_either_order(self):
        rows = (
            "1 1 0:1 / / rw - rootfs rootfs rw\n",
            "2 1 8:1 / / rw - ext4 /dev/sda1 rw\n",
            r"3 2 0:2 / /mnt/bucket\040cache rw - autofs systemd rw" "\n",
            r"4 3 0:3 / /mnt/bucket\040cache rw - fuse.gcsfuse bucket rw" "\n",
            r"5 3 0:4 / /mnt/bucket\040cache/hidden rw - tmpfs tmpfs rw" "\n",
        )
        for order in (rows, rows[::-1]):
            with patch.object(utils, "open", return_value=StringIO("".join(order)), create=True):
                mounts = utils._mountTable()
            self.assertEqual(
                mounts, {"/": "ext4 /dev/sda1", "/mnt/bucket cache": "fuse.gcsfuse bucket"}
            )
            self.assertTrue(utils._bucketPath("/mnt/bucket cache/hidden/data", mounts))

    def test_file_identity_checks_local_and_bucket_metadata_and_paths(self):
        pth = self.src.with_suffix(".bed")
        stat = os.stat
        fields = {
            "st_dev": "device",
            "st_ino": "inode",
            "st_ctime_ns": "ctime_ns",
            "st_size": "size",
            "st_mtime_ns": "mtime_ns",
        }
        for bucket in (False, True):
            with patch.object(utils, "_bucketPath", return_value=bucket):
                key = utils.fileKey(pth)
                for field, name in fields.items():

                    def changed(path, *args, **kw):
                        st = stat(path, *args, **kw)
                        if os.fspath(path) != str(pth):
                            return st
                        vals = {k: getattr(st, k) for k in fields}
                        vals[field] += 1
                        return SimpleNamespace(**vals)

                    with (
                        self.subTest(bucket=bucket, field=field),
                        patch.object(utils.os, "stat", side_effect=changed),
                    ):
                        if bucket and name in ("device", "inode", "ctime_ns"):
                            utils.checkFiles(((pth, key),), "Input changed")
                        else:
                            with self.assertRaisesRegex(ValueError, f"panel.bed.*{name}:.*->"):
                                utils.checkFiles(((pth, key),), "Input changed")
        key = utils.fileKey(pth)
        with patch.object(utils, "_bucketPath", return_value=True):
            with self.assertRaisesRegex(ValueError, "panel.bed.*device:"):
                utils.checkFiles(((pth, key),), "Input changed")

        link = self.root / "input.bed"
        link.symlink_to(self.src.with_suffix(".bed"))
        key = utils.fileKey(link)
        other = self.root / "other.bed"
        other.write_bytes(self.src.with_suffix(".bed").read_bytes())
        link.unlink()
        link.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "input.bed.*path:.*other.bed"):
            utils.checkFiles(((link, key),), "Input changed")
        link.unlink()
        with self.assertRaisesRegex(ValueError, "input.bed.*unavailable"):
            utils.checkFiles(((link, key),), "Input changed")

    def test_local_source_keys_remain_compatible_and_bucket_checkpoints_ignore_old_fields(self):
        key = json.loads(app.inputKey(self.args))
        for cur, pth in zip(key, app._inputPaths(self.args), strict=True):
            st = os.stat(pth)
            self.assertEqual(
                cur,
                dict(
                    path=os.path.realpath(pth),
                    device=st.st_dev,
                    inode=st.st_ino,
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    ctime_ns=st.st_ctime_ns,
                ),
            )
        with patch.object(utils, "_bucketPath", return_value=True):
            current = app.inputKey(self.args)
            old = json.loads(current)
            for cur in old:
                cur.update(device=1, inode=2, ctime_ns=3)
            ckpt = self.root / "fit.ckpt"
            P, Q = np.full((13, 1), 0.5), np.ones((9, 1))
            app.saveCheckpoint(ckpt, P, Q, -1.0, 1, "unsupervised", 42, json.dumps(old))
            app.loadCheckpoint(ckpt, 13, 9, 1, "unsupervised", 42, current)
            st = self.src.with_suffix(".bed").stat()
            os.utime(self.src.with_suffix(".bed"), ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
            with self.assertRaisesRegex(ValueError, "Checkpoint inputs.*panel.bed.*mtime_ns"):
                app.loadCheckpoint(ckpt, 13, 9, 1, "unsupervised", 42, app.inputKey(self.args))

    def test_snapshots_preserve_source_and_active_file_checks_across_backends(self):
        cases = (
            ("bed", True),
            ("bed", False),
            ("bim", True),
            ("fam", True),
            ("beagle", True),
            ("cache", True),
            ("info", True),
            ("snapshot", True),
            ("identifiers", True),
            ("supervised", True),
        )
        for kind, bucket in cases:
            gl = kind in ("beagle", "cache", "info", "snapshot", "identifiers", "supervised")
            cached = kind in ("cache", "snapshot", "identifiers", "supervised")
            cloud = kind in ("snapshot", "identifiers", "supervised")
            runs = (
                ((False, True), (True, True))
                if gl
                else ((False, False), (False, True), (True, False), (True, True))
            )
            for device, checkpoint in runs:
                out = self.root / f"fit-{kind}-{bucket}-{device}-{checkpoint}"
                src = self.root / "panel.beagle.gz" if gl else self.src
                cache = Path(f"{out}.gl.npy")
                if gl:
                    _writeBeagle(src)
                if kind in ("identifiers", "supervised"):
                    utils.readBeagle(src, cache)
                opt = ["--beagle" if gl else "--bfile", str(src)]
                opt += ["--K", "1", "--iter", "1", "--out", str(out)]
                if kind == "supervised":
                    y = self.root / "labels.txt"
                    y.write_text("FID IID POP\ni0 i0 1\ni1 i1 0\ni2 i2 0\n")
                    opt += ["--supervised", str(y)]
                args = buildParser().parse_args(
                    opt
                    + (["--checkpoint", str(out) + ".ckpt"] if checkpoint else [])
                    + (["--gpu"] if device else [])
                    + (["--gl-cache", str(cache)] if cached else [])
                    + (["--write-info"] if kind in ("info", "identifiers") else [])
                )
                pth = cache if cached else src if gl else src.with_suffix("." + kind)
                snapshot = bucket and (kind in ("bed", "beagle", "info") or cloud)
                data, st = (None, None) if gl else (pth.read_bytes(), pth.stat())

                def fit(G, P, Q, _nrm, _y, run, fixed=False):
                    if snapshot:
                        pth.unlink()
                        if kind in ("identifiers", "supervised"):
                            src.unlink()
                        if not gl:
                            np.testing.assert_array_equal(_unpack(G), self.g)
                    else:
                        cur = pth.stat()
                        os.utime(pth, ns=(cur.st_atime_ns, cur.st_mtime_ns + 10**9))
                    if checkpoint:
                        run["save"](P, Q, -1.0, 1)
                    return dict(like=-1.0, iter=1, conv=False, status="iteration limit")

                try:
                    with (
                        self.subTest(kind=kind, bucket=bucket, gpu=device, checkpoint=checkpoint),
                        patch.object(
                            utils,
                            "_bucketPath",
                            side_effect=lambda p, *_: (
                                bucket
                                and (
                                    not gl or str(p) == str(src) or (cloud and str(p) == str(cache))
                                )
                            ),
                        ),
                        patch.object(
                            defaults, "MEMMAP_THRESHOLD_BYTES", 0 if checkpoint else 10**9
                        ),
                        patch.object(functions, "hybridRun", side_effect=fit),
                        patch.object(gpu, "_loadCupy"),
                        patch.object(gpu, "_cudaScope"),
                        patch.object(
                            gpu, "initializeUnsupervised", side_effect=utils.initializeUnsupervised
                        ),
                        redirect_stdout(StringIO()),
                    ):
                        source = app.inputKey(args)
                        if snapshot:
                            app.main(args)
                            self.assertTrue(Path(f"{out}.K1.s42.Q").exists())
                            if checkpoint:
                                with np.load(str(out) + ".ckpt") as saved:
                                    self.assertEqual(str(saved["source"]), source)
                        else:
                            # Updating mtime can also change local ctime
                            with self.assertRaisesRegex(
                                ValueError, f"{pth.name}.*(?:ctime_ns|mtime_ns)"
                            ):
                                app.main(args)
                            self.assertFalse(Path(f"{out}.K1.s42.Q").exists())
                finally:
                    if not gl:
                        if not pth.exists():
                            pth.write_bytes(data)
                        os.utime(pth, ns=(st.st_atime_ns, st.st_mtime_ns))

    def test_bed_changes_during_staging_are_rejected_before_initialization(self):
        pth = self.src.with_suffix(".bed")
        st = pth.stat()
        inspect = shared.inspectPackedRows

        def changed(*args, **kw):
            out = inspect(*args, **kw)
            os.utime(pth, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
            return out

        with (
            patch.object(utils, "_bucketPath", return_value=True),
            patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0),
            patch.object(shared, "inspectPackedRows", side_effect=changed),
            patch.object(
                utils, "initializeUnsupervised", side_effect=AssertionError("Initialized")
            ),
            redirect_stdout(StringIO()),
            self.assertRaisesRegex(ValueError, "while reading.*panel.bed.*mtime_ns"),
        ):
            self.args.out = str(self.root / "fit")
            app.main(self.args)

    def test_bucket_beagle_caches_survive_inode_and_ctime_changes(self):
        src, cache = self.root / "panel.beagle.gz", self.root / "panel.gl.npy"
        _writeBeagle(src)
        stat = os.stat

        def metadata(pth, *args, **kw):
            st = stat(pth, *args, **kw)
            if str(pth) not in (str(src), str(cache), str(cache) + ".freq.npy"):
                return st
            return SimpleNamespace(
                st_size=st.st_size,
                st_mtime_ns=st.st_mtime_ns,
                st_dev=st.st_dev + 1,
                st_ino=st.st_ino + 1,
                st_ctime_ns=st.st_ctime_ns + 1,
            )

        with patch.object(utils, "_bucketPath", return_value=True):
            G, _, _, _, _ = utils.readBeagle(src, cache)
            f = np.empty(4, np.float32)
            kernels.estimateFreq(G, f)
            utils._saveFrequencyCache(G, f)
            with (
                patch.object(utils.os, "stat", side_effect=metadata),
                patch.object(utils, "_writeBeagleData", side_effect=AssertionError("Reparsed")),
            ):
                other, _, _, _, reused = utils.readBeagle(src, cache)
            self.assertTrue(reused)
            np.testing.assert_array_equal(other["data"], G["data"])
            np.testing.assert_array_equal(other["freq"], f)


### Check adversarial io
class AdversarialIoTest(unittest.TestCase):
    def test_bucket_checkpoints_stream_and_preserve_the_previous_file_on_failure(self):
        with tempfile.TemporaryDirectory() as dr:
            pth = Path(dr) / "fit.npz"
            P = np.full((4, 2), 0.5)
            Q = np.full((3, 2), 0.5)

            def interrupt(out, **_dat):
                out.write(b"partial")
                raise OSError("upload failed")

            with (
                patch.object(utils, "_bucketPath", return_value=True),
                patch.object(
                    utils, "_scratchFile", side_effect=AssertionError("Checkpoint scratch")
                ),
                patch.object(os, "open", wraps=os.open) as opened,
            ):
                app.saveCheckpoint(pth, P, Q, -1.0, 1, "unsupervised", 42)
                old = pth.read_bytes()
                with (
                    patch.object(np, "savez", side_effect=interrupt),
                    self.assertRaisesRegex(OSError, "upload failed"),
                ):
                    app.saveCheckpoint(pth, P, Q, -1.0, 2, "unsupervised", 42)
                self.assertEqual(pth.read_bytes(), old)
                self.assertEqual(list(Path(dr).iterdir()), [pth])

            flags = [c.args[1] for c in opened.call_args_list if c.args[1] & os.O_CREAT]
            self.assertEqual(len(flags), 2)
            self.assertTrue(all(f & os.O_WRONLY and not f & os.O_RDWR for f in flags))
            with zipfile.ZipFile(pth) as z:
                self.assertTrue(all(x.flag_bits & 8 for x in z.infolist()))
            p, q, score, it = app.loadCheckpoint(pth, 4, 3, 2, "unsupervised", 42)
            np.testing.assert_array_equal(p, P)
            np.testing.assert_array_equal(q, Q)
            self.assertEqual((score, it), (-1.0, 1))

    def test_temporary_file_retries_collisions_without_following_symlinks(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            target, src = root / "fit.Q", root / "input"
            src.write_text("original\n")
            link = root / ".fit.Q.occupied.tmp"
            try:
                link.symlink_to(src)
            except OSError:
                self.skipTest("Symlinks unavailable")
            ids = [SimpleNamespace(hex=name) for name in ("occupied", "fresh")]
            with patch.object(utils.uuid, "uuid4", side_effect=ids):
                fd, tmp = utils._tempFile(target)
            with os.fdopen(fd, "w") as out:
                out.write("accepted\n")
            self.assertEqual(Path(tmp), root / ".fit.Q.fresh.tmp")
            self.assertEqual(Path(tmp).read_text(), "accepted\n")
            self.assertEqual(src.read_text(), "original\n")
            self.assertTrue(link.is_symlink())

    def test_outputs_and_caches_ignore_obsolete_lock_directories(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            root.chmod(0o755)
            old = root / ".fastmixture2.locks"
            old.write_text("unused\n")
            beagle, cache = root / "tiny.beagle.gz", root / "tiny.gl.npy"
            _writeBeagle(beagle)
            G, _, M, _, cached = utils.readBeagle(beagle, cache)
            self.assertFalse(cached)
            f = np.empty(M, np.float32)
            kernels.estimateFreq(G, f)
            utils._saveFrequencyCache(G, f)
            loaded, _, _, _, cached = utils.readBeagle(beagle, cache)
            self.assertTrue(cached)
            np.testing.assert_array_equal(loaded["data"], G["data"])
            np.testing.assert_array_equal(loaded["freq"], f)

            stage, target = root / "fit.stage", root / "fit.Q"
            target.write_text("previous\n")
            stage.write_text("accepted\n")
            app._publishOutputs([(stage, target)])
            self.assertEqual(target.read_text(), "accepted\n")
            self.assertEqual(old.read_text(), "unused\n")
            self.assertFalse(stage.exists())
            self.assertFalse(Path(app._transactionPath(target)).exists())

    def test_likelihood_cache_rejects_replacement_during_open(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle, cache = root / "tiny.beagle.gz", root / "tiny.gl.npy"
            _writeBeagle(beagle)
            G, _, _, _, _ = utils.readBeagle(beagle, cache)
            expected = G["data"].copy()
            replacement = root / "replacement.npy"
            np.save(replacement, expected[..., ::-1])
            load = np.load

            def replace(*args, **kwargs):
                os.replace(replacement, cache)
                return load(*args, **kwargs)

            with patch.object(utils.np, "load", side_effect=replace):
                self.assertIsNone(utils._openLikelihoodCache(cache, utils._beagleKey(beagle)))
            G, _, _, _, cached = utils.readBeagle(beagle, cache)
            self.assertFalse(cached)
            np.testing.assert_array_equal(G["data"], expected)

    def test_interrupted_text_write_preserves_output_and_removes_staging(self):
        with tempfile.TemporaryDirectory() as dr:
            pth = Path(dr) / "fit.Q"
            pth.write_text("original\n")

            # Interrupt after writing part of the staged output
            def write(out):
                out.write("partial\n")
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                utils._atomicText(pth, write)
            self.assertEqual(pth.read_text(), "original\n")
            self.assertEqual(list(Path(dr).iterdir()), [pth])

    def test_scientific_notation_preserves_normalized_triplets(self):
        x = np.empty((1, 3), dtype=np.float32)
        for e in (-308, -300, -150, -50, -10, -1, 0, 1, 10, 100, 295, 298, 308):
            for mark in ("e", "E"):
                vals = ("1", "2", "7")
                if e == 308:
                    vals = ("0.00000000001", "0.00000000002", "0.00000000007")
                row = " ".join(f"{v}{mark}{e:+d}" for v in vals)
                line = f"m A C {row}\n".encode()
                with self.subTest(exponent=e, marker=mark):
                    self.assertEqual(shared.parseLikelihoodLine(x, line), 0)
                    np.testing.assert_array_equal(x, np.array([[0.1, 0.2, 0.7]], np.float32))

    def test_adversarial_beagle_numbers_are_rejected(self):
        X = np.empty((1, 3), dtype=np.float32)
        self.assertNotEqual(shared.parseLikelihoodLine(X, b"m A C 1+2+3\n"), 0)
        huge = b"9" * 10_000
        self.assertNotEqual(shared.parseLikelihoodLine(X, b"m A C 1e" + huge + b" 0 1\n"), 0)
        self.assertEqual(shared.parseLikelihoodLine(X, b"m A C 1e-" + huge + b" 0 1\n"), 0)
        np.testing.assert_array_equal(X, [[0.0, 0.0, 1.0]])
        self.assertEqual(shared.parseLikelihoodLine(X, b"m A C -1e-50 0.5 0.5\n"), 2)
        X = np.empty((3, 3), dtype=np.float32)
        line = b"m A C -0 0.5 0.5 0.5 -0.0e+2 0.5 0.5 0.5 -0e-10\n"
        self.assertEqual(shared.parseLikelihoodLine(X, line), 0)
        ref = 0.5 * (1 - np.eye(3, dtype=np.float32))
        np.testing.assert_array_equal(X.view(np.uint32), ref.view(np.uint32))
        self.assertTrue(shared.validLikelihoods(X[None]))

        # Subnormal positive triplets normalize cleanly without fast-math reciprocal overflow
        sub = np.empty((3, 3), dtype=np.float32)
        sub_line = (
            b"m A C 0.0001e-308 0 0 "
            b"0.000001e-308 0.000002e-308 0.000007e-308 "
            b"0.000000000000001e-308 0 0\n"
        )
        self.assertEqual(shared.parseLikelihoodLine(sub, sub_line), 0)
        self.assertTrue(np.all(np.isfinite(sub)))
        np.testing.assert_allclose(
            sub,
            np.array([[1.0, 0.0, 0.0], [0.1, 0.2, 0.7], [1.0, 0.0, 0.0]], np.float32),
            atol=1e-6,
        )

    def test_likelihood_batch_preserves_triplets_and_first_bad_row(self):
        M, N = 1_027, 13
        flat = b"1 1 1 "
        var = b"-0 2.5e-2 +.1 "
        lines = tuple(
            b"m A C " + flat * j + var + flat * (N - j - 1) + b"\r\n"
            for j in (i % (N - 2) + 1 for i in range(M))
        )
        X = np.empty((M, N, 3), dtype=np.float32)
        ref = np.empty_like(X)
        seen = np.zeros(N, dtype=np.uint8)
        seen[0] = 1
        self.assertEqual(shared.parseLikelihoodBatch(X, lines, seen), 0)
        for i, line in enumerate(lines):
            self.assertEqual(shared.parseLikelihoodLine(ref[i], line), 0)
        np.testing.assert_array_equal(X.view(np.uint32), ref.view(np.uint32))
        np.testing.assert_array_equal(seen, [1] * (N - 1) + [0])

        bad = list(lines)
        bad[103] = b"m A C 1+2+3\n"
        bad[-1] = b"m A C 0 0 0"
        self.assertEqual(shared.parseLikelihoodBatch(X, tuple(bad)), 104)

    def test_readonly_likelihood_validation_rejects_nonfinite_values(self):
        for bad in (np.nan, np.inf, -np.inf):
            L = np.array([[[0.5, 0.25, 0.25]]], dtype=np.float32)
            L[0, 0, 0] = bad
            L.flags.writeable = False
            self.assertFalse(shared.validLikelihoods(L))
            with self.assertRaisesRegex(ValueError, "finite normalized"):
                kernels.likelihoodData(L)

    def test_corrupt_or_replaced_likelihood_cache_rebuilds(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle, cache = root / "tiny.beagle.gz", root / "tiny.gl.npy"
            _writeBeagle(beagle)
            G, _, _, _, cached = utils.readBeagle(beagle, cache)
            self.assertFalse(cached)
            expected = G["data"].copy()
            del G

            # NaN payload, malformed JSON metadata, and NPZ containers all trigger rebuild
            L = np.load(cache, mmap_mode="r+")
            L[0, 0, 0] = np.nan
            L.flush()
            del L
            G, _, _, _, cached = utils.readBeagle(beagle, cache)
            self.assertFalse(cached)
            self.assertTrue(shared.validLikelihoods(G["data"]))
            del G

            Path(f"{cache}.json").write_text("[]\n")
            G, _, _, _, cached = utils.readBeagle(beagle, cache)
            self.assertFalse(cached)
            self.assertTrue(shared.validLikelihoods(G["data"]))
            del G

            with open(cache, "wb") as out:
                np.savez(out, data=np.zeros((4, 3, 3), dtype=np.float32))
            G, _, _, _, cached = utils.readBeagle(beagle, cache)
            self.assertFalse(cached)
            self.assertTrue(shared.validLikelihoods(G["data"]))
            del G

            # Non-finite metadata dimensions rebuild cleanly
            meta = Path(f"{cache}.json")
            for field in ("markers", "samples"):
                for val in (np.inf, -np.inf):
                    with self.subTest(field=field, value=val):
                        dat = json.loads(meta.read_text())
                        dat[field] = val
                        meta.write_text(json.dumps(dat))
                        G, _, M, N, cached = utils.readBeagle(beagle, cache)
                        self.assertFalse(cached)
                        self.assertEqual((M, N), expected.shape[:2])
                        np.testing.assert_array_equal(G["data"], expected)
                        del G

            # Replaced cache file invalidates existing metadata
            flat = np.full((4, 3, 3), np.float32(1 / 3), dtype=np.float32)
            with open(cache, "wb") as out:
                np.save(out, flat)
            self.assertIs(utils._openLikelihoodCache(cache, utils._beagleKey(beagle)), None)

    def test_beagle_source_change_during_parse_is_rejected(self):
        with tempfile.TemporaryDirectory() as dr:
            beagle = Path(dr) / "tiny.beagle.gz"
            _writeBeagle(beagle)
            src = utils._beagleKey(beagle)
            changed = {**src, "mtime_ns": src["mtime_ns"] + 1}
            calls = 0

            # Return the changed identity after the initial source snapshot
            def key(_pth, _mounts=None):
                nonlocal calls
                calls += 1
                return src if calls == 1 else changed

            with (
                patch.object(utils, "_beagleKey", side_effect=key),
                self.assertRaisesRegex(ValueError, "Beagle input changed while reading"),
            ):
                utils.readBeagle(beagle)

    def test_failed_likelihood_metadata_write_cannot_authenticate_new_cache(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle, cache = root / "tiny.beagle.gz", root / "tiny.gl.npy"
            _writeBeagle(beagle)
            G, _, _, _, _ = utils.readBeagle(beagle, cache)
            del G
            _writeBeagle(beagle, M=5)
            with (
                patch.object(utils, "_writeLikelihoodMeta", side_effect=OSError("disk full")),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                utils.readBeagle(beagle, cache)
            self.assertFalse(Path(f"{cache}.json").exists())

    def test_output_and_checkpoint_path_aliasing(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle, ckpt = root / "tiny.beagle.gz", root / "fit.npz"
            _writeBeagle(beagle)
            ckpt.touch()
            args = parser.parse_args(
                ["--beagle", str(beagle), "-k", "2", "--out", str(root / "fit")]
            )
            q, p, se, log = (root / name for name in ("q", "p", "se", "log"))
            for alias in (beagle, root / "symbolic", root / "hard"):
                if alias.name == "symbolic":
                    alias.symlink_to(beagle)
                elif alias.name == "hard":
                    os.link(beagle, alias)
                with self.assertRaisesRegex(ValueError, "Likelihood cache path aliases Beagle"):
                    app._validatePaths(args, q, p, se, log, alias)
            cache = root / "cache.gl.npy"
            Path(f"{cache}.meta").symlink_to(beagle)
            with self.assertRaisesRegex(ValueError, "Likelihood variant metadata path aliases"):
                app._validatePaths(args, q, p, se, log, cache)
            Path(f"{cache}.meta").unlink()
            Path(f"{cache}.meta").mkdir()
            with self.assertRaisesRegex(ValueError, "Likelihood variant metadata path is a dir"):
                app._validatePaths(args, q, p, se, log, cache)

            resumed = parser.parse_args(
                [
                    "--beagle",
                    str(beagle),
                    "-k",
                    "2",
                    "--resume",
                    str(ckpt),
                    "--out",
                    str(root / "fit"),
                ]
            )
            app._validatePaths(resumed, q, p, se, log, None)

    def test_plink_metadata_validation_and_line_endings(self):
        with tempfile.TemporaryDirectory() as dr:
            pfx = Path(dr) / "tiny"
            pfx.with_suffix(".fam").write_text("F I 0 0 0 -9\n\n")
            with self.assertRaisesRegex(ValueError, "Invalid FAM row 2"):
                utils.readPlink(pfx)

            pfx.with_suffix(".fam").write_text("F I 0 0 0 -9\n")
            pfx.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01\x00")
            pfx.with_suffix(".bim").write_text("1 rs 0 1 A\n")
            with self.assertRaisesRegex(ValueError, "Invalid BIM row 1"):
                utils.readPlink(pfx)

            row = "α" * (1_048_576 + 1) + " b c d e f\n"
            cases = (
                (b"", 0),
                (b"a b c d e f", 1),
                (b"a b c d e f\r\na b c d e f\r", 2),
                ("a\u2003b\t\vc\fd\u00a0e\u202ff\n".encode(), 1),
                (row.encode(), 1),
                (b"\n", "Invalid BIM row 1"),
                (b"a b c d e f g\n", "Invalid BIM row 1"),
                (b"a b c d e f\n  ", "Invalid BIM row 2"),
                ((row + "a b c d e\n").encode(), "Invalid BIM row 2"),
                (b"\xff", "Invalid text encoding"),
            )
            pth = Path(dr) / "panel.bim"
            for i, (data, want) in enumerate(cases):
                with self.subTest(case=i):
                    pth.write_bytes(data)
                    if isinstance(want, int):
                        self.assertEqual(utils._plinkRowCount(pth, 6, "BIM"), want)
                    else:
                        with self.assertRaisesRegex(ValueError, want):
                            utils._plinkRowCount(pth, 6, "BIM")

    def test_plink_always_returns_packed_storage_with_exact_missing_counts(self):
        G = np.array([[0, 1, 2, 9, 1], [9, 9, 9, 9, 9], [2, 9, 0, 1, 2]], dtype=np.uint8)
        expected = 2.0 * np.sum(G != 9, axis=0)
        with tempfile.TemporaryDirectory() as dr:
            pfx = Path(dr) / "small"
            writePlink(pfx, G)
            for cutoff, mapped in ((10**9, False), (0, True)):
                with (
                    self.subTest(mapped=mapped),
                    patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", cutoff),
                ):
                    X, nrm, M, N = utils.readPlink(pfx)
                    self.assertTrue(kernels.isPacked(X))
                    self.assertEqual(kernels.isMemoryMapped(X), mapped)
                    self.assertEqual((M, N), G.shape)
                    self.assertEqual(X["data"].shape, (3, 2))
                    self.assertEqual(X["data"].nbytes, 6)
                    np.testing.assert_array_equal(_unpack(X), G)
                    np.testing.assert_array_equal(nrm, expected)
                    np.testing.assert_allclose(X["freq"], [0.5, -1.0, 0.625], atol=0.0, rtol=0)

    def test_checkpoint_rejects_vector_metadata_and_relative_q_error(self):
        P = np.full((2, 2), 0.5)
        Q = np.array([[1.0, 1e-8], [0.5, 0.5]])
        with tempfile.TemporaryDirectory() as dr:
            pth = Path(dr) / "bad.npz"
            app.saveCheckpoint(pth, P, Q, -1.0, 1, "unsupervised", 42)
            with self.assertRaisesRegex(ValueError, "outside the simplex"):
                app.loadCheckpoint(pth, 2, 2, 2, "unsupervised", 42)

            with np.load(pth, allow_pickle=False) as old:
                dat = {name: old[name] for name in old.files}
            dat["version"] = np.array([app.CHECKPOINT_VERSION])
            np.savez(pth, **dat)
            with self.assertRaisesRegex(ValueError, "scalar metadata"):
                app.loadCheckpoint(pth, 2, 2, 2, "unsupervised", 42)

    def test_resume_recomputes_the_exact_objective(self):
        rng = np.random.default_rng(13)
        G = rng.integers(0, 3, size=(4, 4), dtype=np.uint8)
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            pfx, out, ckpt = root / "tiny", root / "fit", root / "fit.npz"
            writePlink(pfx, G)
            args = parser.parse_args(
                [
                    "--bfile",
                    str(pfx),
                    "-k",
                    "2",
                    "--iter",
                    "1",
                    "--resume",
                    str(ckpt),
                    "--no-freqs",
                    "--out",
                    str(out),
                ]
            )
            key = app.inputKey(args)
            P = rng.uniform(0.2, 0.8, (4, 2))
            Q = rng.dirichlet(np.ones(2), 4)
            app.saveCheckpoint(ckpt, P, Q, 1e300, 0, "unsupervised", 42, key)
            true = kernels.loglike(packGenotypes(G), P, Q)
            seen = {}

            # Capture the recomputed resumed likelihood
            def fit(_G, _P, _Q, _nrm, _y, run, fixed=False):
                seen["L"] = run["L0"]
                return {"like": run["L0"], "iter": 0, "status": "converged"}

            with (
                patch("fastmixture2.functions.hybridRun", side_effect=fit),
                redirect_stdout(StringIO()),
            ):
                app.main(args)
            np.testing.assert_allclose(seen["L"], true, rtol=0.0, atol=1e-12)

    def test_gpu_resume_defers_exact_objective_to_cuda(self):
        rng = np.random.default_rng(14)
        G = rng.integers(0, 3, size=(4, 4), dtype=np.uint8)
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            pfx, out, ckpt = root / "tiny", root / "fit", root / "fit.npz"
            writePlink(pfx, G)
            args = parser.parse_args(
                [
                    "--bfile",
                    str(pfx),
                    "-k",
                    "2",
                    "--gpu",
                    "--iter",
                    "1",
                    "--resume",
                    str(ckpt),
                    "--no-freqs",
                    "--out",
                    str(out),
                ]
            )
            key = app.inputKey(args)
            P = rng.uniform(0.2, 0.8, (4, 2))
            Q = rng.dirichlet(np.ones(2), 4)
            app.saveCheckpoint(ckpt, P, Q, -1.0, 7, "unsupervised", 42, key)
            seen = {}

            def fit(_G, _P, _Q, _nrm, _y, run, fixed=False):
                self.assertIsNotNone(gpu._CUDA_SCOPE.get())
                seen.update(run)
                return {"like": -1.0, "iter": run["off"], "status": "converged"}

            save = utils.saveQ

            def saveQ(*args, **kwargs):
                self.assertIsNone(gpu._CUDA_SCOPE.get())
                save(*args, **kwargs)

            with (
                patch.object(gpu, "_loadCupy"),
                patch("fastmixture2.functions.hybridRun", side_effect=fit),
                patch.object(utils, "saveQ", side_effect=saveQ) as write,
                redirect_stdout(StringIO()),
            ):
                app.main(args)
            write.assert_called_once()
            self.assertEqual(seen["off"], 7)
            self.assertNotIn("L0", seen)

    def test_matrix_outputs_publish_as_one_staged_generation(self):
        G = np.zeros((3, 3), dtype=np.uint8)
        P = np.full((3, 2), 0.5)
        Q = np.full((3, 2), 0.5)
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            pfx, out = root / "tiny", root / "fit"
            writePlink(pfx, G)
            args = parser.parse_args(["--bfile", str(pfx), "-k", "2", "--out", str(out)])
            stem = Path(f"{out}.K2.s42")
            qth, pth, log = Path(f"{stem}.Q"), Path(f"{stem}.P"), Path(f"{stem}.log")
            for pth0 in (qth, pth, log):
                pth0.write_text("previous\n")

            fit = {"like": -1.0, "iter": 0, "status": "converged"}
            with (
                patch.object(utils, "initializeUnsupervised", return_value=(P.copy(), Q.copy())),
                patch("fastmixture2.functions.hybridRun", return_value=fit),
                patch.object(utils, "saveP", side_effect=OSError("disk full")),
                redirect_stdout(StringIO()),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                app.main(args)
            self.assertTrue(qth.read_text() == pth.read_text() == log.read_text() == "previous\n")

            write_section = app._writeSection

            # Fail while appending the final runtime section
            def failFinal(out, name, rows):
                if name == "Runtime":
                    raise OSError("disk full")
                write_section(out, name, rows)

            with (
                patch.object(utils, "initializeUnsupervised", return_value=(P.copy(), Q.copy())),
                patch("fastmixture2.functions.hybridRun", return_value=fit),
                patch.object(app, "_writeSection", side_effect=failFinal),
                redirect_stdout(StringIO()),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                app.main(args)
            self.assertTrue(qth.read_text() == pth.read_text() == log.read_text() == "previous\n")

    def test_bucket_outputs_stage_locally_until_publish(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr).resolve()
            bucket, scratch = root / "bucket", root / "scratch"
            bucket.mkdir()
            scratch.mkdir()
            pfx, out = root / "tiny", bucket / "fit"
            writePlink(pfx, np.ones((3, 3), np.uint8))
            args = buildParser().parse_args(
                [
                    "--bfile",
                    str(pfx),
                    "-k",
                    "2",
                    "--out",
                    str(out),
                    "--random-init",
                    "--bootstrap",
                    "2",
                    "--bootstrap-block",
                    "1",
                ]
            )
            files = [Path(f"{out}.K2.s42.{ext}") for ext in ("Q", "Q_se", "P", "log")]
            old = "previous\n"
            for pth in files:
                pth.write_text(old)

            def mountKind(pth, _mounts=None):
                if Path(pth).is_relative_to(bucket) or Path(pth) == pfx.with_suffix(".bed"):
                    return "fuse.gcsfuse"
                return "ext4 disk"

            def fit(G, *_args, **_kw):
                self.assertCountEqual(bucket.iterdir(), files)
                self.assertEqual(len(list(scratch.glob("*/fit.K2.s42.log"))), 1)
                self.assertIsNone(G["data"].base.filename)
                refs.append(weakref.ref(G["data"].base))
                return {"like": -1.0, "iter": 0, "status": "converged"}

            def boot(G, *_args, **_kw):
                self.assertIs(G["data"].base, refs[-1]())
                return np.zeros((3, 2))

            save = utils.saveQ
            copy = shutil.copyfileobj
            copies = {}
            refs = []

            def saveQ(*args, **kw):
                self.assertIsNone(refs[-1]())
                save(*args, **kw)

            def transfer(src, dst, length):
                pth = Path(src.name)
                self.assertEqual(pth.parent.parent, scratch)
                self.assertEqual(length, 16 << 20)
                self.assertTrue(all(pth.read_text() == old for pth in files))
                copies[pth.name] = pth.read_text()
                if fail and pth.suffix == ".P":
                    dst.write(b"partial\n")
                    raise OSError("upload failed")
                copy(src, dst, length)

            for fail in (True, False):
                copies.clear()
                with (
                    self.subTest(fail=fail),
                    patch.dict(os.environ, {"TMPDIR": str(bucket), "SLURM_TMPDIR": str(scratch)}),
                    patch.object(utils, "_scratchKind", side_effect=mountKind),
                    patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0),
                    patch.object(functions, "hybridRun", new=fit),
                    patch.object(functions, "bootRun", new=boot),
                    patch.object(utils, "saveQ", new=saveQ),
                    patch.object(shutil, "copyfileobj", side_effect=transfer),
                    redirect_stdout(StringIO()),
                ):
                    if fail:
                        with self.assertRaisesRegex(OSError, "upload failed"):
                            app.main(args)
                        self.assertTrue(all(pth.read_text() == old for pth in files))
                    else:
                        app.main(args)
                        self.assertEqual({pth.name: pth.read_text() for pth in files}, copies)
                    self.assertCountEqual(bucket.iterdir(), files)
                    self.assertEqual(list(scratch.iterdir()), [])

    def test_output_transaction_rollback_and_recovery_retry(self):
        replace, restore, unlink = os.replace, app._restoreOutput, os.unlink

        # Partial commit rolls back cleanly and removes transaction file
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr).resolve()
            old = [root / f"old-{i}" for i in range(3)]
            new = [root / f"new-{i}" for i in range(3)]
            for i, (o, n) in enumerate(zip(old, new, strict=True)):
                o.write_text(f"old {i}\n")
                n.write_text(f"new {i}\n")

            def failMid(src, dst):
                if os.fspath(src) == os.fspath(new[1]) and os.fspath(dst) == os.fspath(old[1]):
                    raise OSError("publish failed")
                replace(src, dst)

            with (
                patch.object(app.os, "replace", side_effect=failMid),
                self.assertRaisesRegex(OSError, "publish failed"),
            ):
                app._publishOutputs(list(zip(new, old)))
            self.assertEqual([p.read_text() for p in old], [f"old {i}\n" for i in range(3)])
            self.assertFalse(Path(app._transactionPath(old[0])).exists())

        # Failed rollback retains backup until explicit recovery completes
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr).resolve()
            old = [root / f"old-{i}" for i in range(3)]
            new = [root / f"new-{i}" for i in range(3)]
            for i, (o, n) in enumerate(zip(old, new, strict=True)):
                o.write_text(f"old {i}\n")
                n.write_text(f"new {i}\n")

            def failLast(src, dst):
                if Path(src) == new[2] and Path(dst) == old[2]:
                    raise OSError("publish failed")
                replace(src, dst)

            def failRestore(src, dst):
                if Path(dst) == old[1]:
                    raise OSError("restore failed")
                restore(src, dst)

            with (
                patch.object(app.os, "replace", side_effect=failLast),
                patch.object(app, "_restoreOutput", side_effect=failRestore),
                self.assertRaisesRegex(OSError, "Recovery files"),
            ):
                app._publishOutputs(list(zip(new, old)))
            self.assertEqual([p.read_text() for p in old], ["old 0\n", "new 1\n", "old 2\n"])
            kept = list(root.glob(".old-1.*.rollback"))
            self.assertTrue(len(kept) == 1 and kept[0].read_text() == "old 1\n")
            txn = app._transactionPath(old[0])
            app._recoverOutputs(txn, old)
            self.assertEqual([p.read_text() for p in old], [f"old {i}\n" for i in range(3)])
            self.assertFalse(Path(txn).exists())

        # Recovered state retries cleanup without replaying restore
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr).resolve()
            old = [root / f"old-{i}" for i in range(2)]
            new = [root / f"new-{i}" for i in range(2)]
            for i, (o, n) in enumerate(zip(old, new, strict=True)):
                o.write_text(f"old {i}\n")
                n.write_text(f"new {i}\n")

            def failSecond(src, dst):
                if Path(src) == new[1] and Path(dst) == old[1]:
                    raise OSError("publish failed")
                replace(src, dst)

            with (
                patch.object(app.os, "replace", side_effect=failSecond),
                patch.object(app.os, "unlink", side_effect=_failRollbackUnlink(unlink)),
                self.assertRaisesRegex(OSError, "Recovery files"),
            ):
                app._publishOutputs(list(zip(new, old)))
            txn = app._transactionPath(old[0])
            self.assertEqual(app._readTransaction(txn, old)["state"], "recovered")
            with patch.object(app, "_restoreOutput", side_effect=AssertionError("replayed")):
                app._recoverOutputs(txn, old)
            self.assertEqual([p.read_text() for p in old], [f"old {i}\n" for i in range(2)])
            self.assertFalse(Path(txn).exists())

        # Leaf symlinks are replaced and rolled back without modifying their target
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr).resolve()
            ext = root / "external"
            ext.mkdir()
            target = ext / "keep.txt"
            target.write_text("protected\n")
            out0, out1 = root / "fit.Q", root / "fit.log"
            os.symlink(target, out0)
            out1.write_text("old log\n")
            stg0, stg1 = root / "new.Q", root / "new.log"
            stg0.write_text("new q\n")
            stg1.write_text("new log\n")

            def failLog(src, dst):
                if Path(src) == stg1 and Path(dst) == out1:
                    raise OSError("publish failed")
                replace(src, dst)

            with (
                patch.object(app.os, "replace", side_effect=failLog),
                self.assertRaisesRegex(OSError, "publish failed"),
            ):
                app._publishOutputs([(stg0, out0), (stg1, out1)])
            self.assertTrue(out0.is_symlink())
            self.assertEqual(os.readlink(out0), os.fspath(target))
            self.assertEqual(target.read_text(), "protected\n")
            self.assertEqual(out1.read_text(), "old log\n")

            stg0.write_text("final q\n")
            app._publishOutputs([(stg0, out0), (stg1, out1)])
            self.assertFalse(out0.is_symlink())
            self.assertEqual(out0.read_text(), "final q\n")
            self.assertEqual(target.read_text(), "protected\n")

    def test_output_transaction_durable_states_validation_and_cleanup_warning(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            target, old = root / "fit.Q", root / ".fit.Q.saved.rollback"
            target.write_text("accepted\n")
            old.write_text("previous\n")
            txn = app._transactionPath(target)
            for state in (None, True, 1, [], {}, ["committed"], "invalid"):
                with self.subTest(invalid_state=state):
                    dat = {
                        "version": app.OUTPUT_TRANSACTION_VERSION,
                        "state": state,
                        "files": [{"target": str(target), "backup": str(old), "original": True}],
                    }
                    app._writeTransaction(txn, dat)
                    with self.assertRaisesRegex(OSError, "Invalid output transaction"):
                        app._recoverOutputs(txn, [target])
                    self.assertEqual(target.read_text(), "accepted\n")
                    self.assertEqual(old.read_text(), "previous\n")
                    self.assertTrue(Path(txn).exists())
            old.unlink()
            Path(txn).unlink()

            stage = root / "new.Q"
            for state in ("preparing", "publishing", "committed"):
                target.write_text("old\n")
                backup = root / f".{target.name}.{state}.rollback"
                app._cloneOutput(target, backup)
                dat = {
                    "version": app.OUTPUT_TRANSACTION_VERSION,
                    "state": state,
                    "files": [{"target": str(target), "backup": str(backup), "original": True}],
                }
                app._writeTransaction(txn, dat)
                if state != "preparing":
                    stage.write_text("new\n")
                    os.replace(stage, target)
                app._recoverOutputs(txn, [target])
                self.assertEqual(target.read_text(), "new\n" if state == "committed" else "old\n")
                self.assertFalse(backup.exists())
                self.assertFalse(Path(txn).exists())

            # Busy rollback files emit stderr warning on commit cleanup and clear on recovery
            target.write_text("old\n")
            stage.write_text("new\n")
            err = StringIO()
            with (
                patch.object(app.os, "unlink", side_effect=_failRollbackUnlink(os.unlink)),
                redirect_stderr(err),
            ):
                app._publishOutputs([(stage, target)])
            self.assertEqual(target.read_text(), "new\n")
            self.assertIn("recovery files remain", err.getvalue())
            self.assertTrue(Path(txn).exists())
            app._recoverOutputs(txn, [target])
            self.assertFalse(Path(txn).exists())

    def test_output_transaction_regular_files_superset_and_tombstones(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            target, source, stage = root / "fit.Q", root / "new.Q", root / "stage.Q"
            target.write_text("old\n")
            source.write_text("new\n")
            stage.symlink_to(source)
            with self.assertRaisesRegex(OSError, "regular file"):
                app._publishOutputs([(stage, target)])
            self.assertEqual(target.read_text(), "old\n")
            self.assertFalse(Path(app._transactionPath(target)).exists())

        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            q, p, se, log = (root / f"fit.{name}" for name in ("Q", "P", "Q_se", "log"))
            txn = app._transactionPath(q)
            rows = []
            for pth in (q, p, log):
                pth.write_text("old\n")
                old = root / f".{pth.name}.saved.rollback"
                app._cloneOutput(pth, old)
                stage = root / f"committed-{pth.name}"
                stage.write_text("committed\n")
                os.replace(stage, pth)
                rows.append({"target": str(pth), "backup": str(old), "original": True})
            app._writeTransaction(
                txn,
                {"version": app.OUTPUT_TRANSACTION_VERSION, "state": "committed", "files": rows},
            )
            q_new, log_new = root / "new.Q", root / "new.log"
            q_new.write_text("projection\n")
            log_new.write_text("projection\n")
            app._publishOutputs([(q_new, q), (log_new, log)], (q, p, se, log))
            self.assertTrue(q.read_text() == log.read_text() == "projection\n")
            self.assertEqual(p.read_text(), "committed\n")
            self.assertFalse(Path(txn).exists())

            # Optional tombstones remove superseded P and Q_se outputs atomically
            for pth in (q, p, se, log):
                pth.write_text("old\n")
            q_new.write_text("new Q\n")
            log_new.write_text("new log\n")
            app._publishOutputs(
                [(q_new, q), (None, p), (None, se), (log_new, log)], (q, p, se, log)
            )
            self.assertEqual(q.read_text(), "new Q\n")
            self.assertEqual(log.read_text(), "new log\n")
            self.assertTrue(not p.exists() and not se.exists())

    def test_supervision_and_cuda_preflight_validation(self):
        G = np.zeros((3, 3), dtype=np.uint8)
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            pfx, y = root / "tiny", root / "labels.txt"
            writePlink(pfx, G)
            y.write_text("0\n0\n0\n")
            args = parser.parse_args(
                ["--bfile", str(pfx), "-k", "2", "--supervised", str(y), "--out", str(root / "fit")]
            )
            with (
                redirect_stdout(StringIO()),
                self.assertRaisesRegex(ValueError, "reference sample"),
            ):
                app.main(args)

        args = parser.parse_args(["--beagle", "missing.gz", "-k", "2", "--gpu"])
        with (
            patch.object(app, "_validateArgs"),
            patch.object(gpu, "_loadCupy", side_effect=ValueError("no CUDA")),
            patch.object(app, "inputKey", side_effect=AssertionError("input inspected")),
            self.assertRaisesRegex(ValueError, "no CUDA"),
        ):
            app.main(args)

    def test_storage_and_optimizer_state_validation(self):
        for shape in ((8,), (2, 4, 2)):
            with self.assertRaisesRegex(ValueError, "two-dimensional"):
                kernels.packedGenotypes(np.zeros(shape, dtype=np.uint8), 8)
        for B, N in ((np.empty((0, 1), dtype=np.uint8), 1), (np.empty((1, 0), dtype=np.uint8), 0)):
            with self.assertRaisesRegex(ValueError, "dimensions must be positive"):
                kernels.packedGenotypes(B, N)
        for shape in ((0, 1, 3), (1, 0, 3)):
            with self.assertRaisesRegex(ValueError, "dimensions must be positive"):
                kernels.likelihoodData(np.empty(shape, dtype=np.float32))

        raw = np.zeros((8, 6), dtype=np.uint8)
        P, Q, nrm = np.full((8, 2), 0.5), np.full((6, 2), 0.5), np.full(6, 16.0)
        rng = np.random.default_rng(37)
        for call in (
            lambda: kernels.validateStorage(raw),
            lambda: functions.sqpRun(raw, P, Q, nrm, None, {"iter": 1}),
            lambda: functions.hybridRun(raw, P, Q, nrm, None, {"iter": 1}),
            lambda: utils.initializeUnsupervised(raw, 2, rng),
        ):
            with self.assertRaisesRegex(
                ValueError, "requires packed genotype or likelihood storage"
            ):
                call()

        G = packGenotypes(raw)
        for samples in (0, 9, True, 6.0):
            with self.subTest(samples=samples):
                with self.assertRaisesRegex(ValueError, "sample count"):
                    kernels.validateStorage(dict(G, samples=samples))
        for meta in (
            {"fold": 0},
            {"fold": -1, "folds": 3, "fold_seed": 0},
            {"fold": 3, "folds": 3, "fold_seed": 0},
            {"fold": 0, "folds": 1, "fold_seed": 0},
            {"fold": 0, "folds": 3, "fold_seed": -1},
        ):
            with self.subTest(meta=meta):
                with self.assertRaisesRegex(ValueError, "fold metadata"):
                    kernels.validateStorage(dict(G, **meta))
        with self.assertRaisesRegex(ValueError, "dimensions do not match"):
            kernels.validateOptimizerState(
                G, np.full((7, 2), 0.5), np.full((6, 2), 0.5), np.full(6, 16.0), None
            )

    def test_large_sample_frequency_accumulators_do_not_saturate(self):
        N = 20_000_000
        L = (N + 3) // 4
        B = np.empty((1, L), dtype=np.uint8)
        B[:, : L // 2] = 0x00
        B[:, L // 2 :] = 0xFF
        f = np.empty(1, dtype=np.float32)
        shared.estimateFreqPacked(B, f, N)
        np.testing.assert_array_equal(f, [0.5])

    def test_native_workspace_overflow_and_dimension_guards(self):
        B = np.zeros((1, 1), dtype=np.uint8)
        P = np.full((1, 2), 0.5)
        Q = P.copy()
        P1, T = np.full_like(P, -7.0), np.full_like(P, -7.0)
        n = np.full(1, -7.0)
        N = np.iinfo(np.intp).max
        for fn, args, msg in (
            (em.accelPacked, (B, P, P1, Q, T, N), "EM workspace"),
            (shared.countPackedRows, (B, n, N), "shared kernel workspace"),
            (shared.countPackedRowsFold, (B, n, N, 0, 2, 0), "shared kernel workspace"),
        ):
            with self.subTest(kernel=fn.__name__):
                with self.assertRaisesRegex(MemoryError, msg):
                    fn(*args)
                np.testing.assert_array_equal(P1, -7.0)
                np.testing.assert_array_equal(T, -7.0)
                np.testing.assert_array_equal(n, -7.0)
        for bad in (0, -1):
            with self.subTest(N=bad):
                with self.assertRaisesRegex(ValueError, "EM dimensions must be positive"):
                    em.accelPacked(B, P, P.copy(), P, P.copy(), bad)

    def test_prelock_io_and_validation_guards(self):
        # _writeAll completes partial unbuffered writes and fails on zero-byte progress
        buf = bytearray()

        class PartialWriter:
            def __init__(self, step, stall=False):
                self.step = step
                self.stall = stall
                self.calls = 0

            def write(self, view):
                self.calls += 1
                if self.stall and self.calls > 1:
                    return 0
                chunk = bytes(view[: self.step])
                buf.extend(chunk)
                return len(chunk)

        src_arr = np.arange(17, dtype=np.uint8)
        w_ok = PartialWriter(5)
        self.assertTrue(utils._writeAll(w_ok, src_arr))
        self.assertEqual(bytes(buf), src_arr.tobytes())
        self.assertEqual(w_ok.calls, 4)
        self.assertFalse(utils._writeAll(PartialWriter(5, stall=True), src_arr))

        # Empty write paths are rejected by _validatePaths
        with tempfile.TemporaryDirectory() as dr:
            pfx = Path(dr) / "p"
            writePlink(pfx, np.ones((4, 3), np.uint8))
            base = SimpleNamespace(
                bfile=str(pfx),
                beagle=None,
                supervised=None,
                projection=None,
                resume=None,
                checkpoint=None,
            )
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                app._validatePaths(
                    SimpleNamespace(**{**base.__dict__, "checkpoint": ""}),
                    str(pfx) + ".Q",
                    str(pfx) + ".P",
                    str(pfx) + ".Q_se",
                    str(pfx) + ".log",
                    None,
                )
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                app._validatePaths(
                    base,
                    str(pfx) + ".Q",
                    str(pfx) + ".P",
                    str(pfx) + ".Q_se",
                    str(pfx) + ".log",
                    "",
                )

            # Short annotated projection row raises ValueError rather than IndexError
            bad_proj = Path(dr) / "short.P"
            bad_proj.write_text("SNP A1 A2 P1 P2\nrs1 A G 0.2 0.8\nrs2 A G 0.5\n")
            with self.assertRaisesRegex(
                ValueError, "Projection P matrix must have shape|invalid column index"
            ):
                utils.readProjection(
                    str(bad_proj), 2, 2, rows=iter([("rs1", "A", "G"), ("rs2", "A", "G")])
                )

            # _localLikelihoods rejects a .npy cache with trailing or missing payload bytes
            bad_npy = Path(dr) / "extra.gl.npy"
            with open(bad_npy, "wb") as out:
                np.lib.format.write_array(
                    out,
                    np.tile([0.5, 0.25, 0.25], (2, 3, 1)).astype(np.float32),
                    version=(1, 0),
                    allow_pickle=False,
                )
                out.write(b"\x00")
            self.assertIsNone(
                utils._localLikelihoods(str(bad_npy), (2, 3, 3), bad_npy.stat().st_size, None)
            )

        # packedGenotypes clears mapped when copying dtype or layout
        raw = np.zeros((4, 2), dtype=np.uint8)
        G_cast = kernels.packedGenotypes(raw.astype(np.int16), 8, mapped=True)
        self.assertFalse(G_cast["mapped"])
        G_fort = kernels.packedGenotypes(np.asfortranarray(raw), 8, mapped=True)
        self.assertFalse(G_fort["mapped"])

        # _sampleData coerces int64 marker and sample index arrays
        G_p = packGenotypes(np.ones((6, 5), dtype=np.uint8))
        G_l = kernels.likelihoodData(np.tile([0.5, 0.25, 0.25], (6, 5, 1)).astype(np.float32))
        s64 = np.array([0, 2, 4], dtype=np.int64)
        i64 = np.array([0, 2, 4], dtype=np.int64)
        r64 = np.array([1, 3], dtype=np.int64)
        for G_cur in (G_p, G_l):
            A, C = utils._sampleData(G_cur, s64, i64, r64, 1 << 20)
            self.assertEqual((kernels.genotypeShape(A), kernels.genotypeShape(C)), ((3, 3), (3, 2)))

    def test_fast_projection_alignment_matches_python_and_preserves_errors(self):
        bim_lines = [
            "1 rs1 0 100 A G\n",
            "1 rs2 0 200 A G\n",
            "1 rs3 0 300 A G\n",
            "1 rs4 0 400 A G\n",
            "1 rs5 0 500 A T\n",
            "1 rs6 0 600 C G\n",
        ]
        proj_rows = [
            "rs1 A G 0.2000000000 0.8000000000\n",
            "rs2 G A 0.3000000000 0.7000000000\n",
            "rs3 T C 0.4000000000 0.6000000000\n",
            "rs4 C T 0.1000000000 0.9000000000\n",
            "rs5 T A 0.2500000000 0.7500000000\n",
            "rs6 C G 0.3500000000 0.6500000000\n",
        ]
        text = "".join(proj_rows)
        ref_rows = [
            ("rs1", "A", "G"),
            ("rs2", "A", "G"),
            ("rs3", "A", "G"),
            ("rs4", "A", "G"),
            ("rs5", "A", "T"),
            ("rs6", "C", "G"),
        ]
        base = np.array(
            [[0.2, 0.8], [0.3, 0.7], [0.4, 0.6], [0.1, 0.9], [0.25, 0.75], [0.35, 0.65]],
            dtype=np.float64,
        )
        expected = base.copy()
        expected[[1, 3, 4]] = 1.0 - expected[[1, 3, 4]]

        # Ambiguous reversed SNP (rs5: A/T vs T/A) must flip when allowed and fail cleanly otherwise
        p_txt = base.copy()
        self.assertEqual(
            shared.alignProjectionText(text, "".join(bim_lines), p_txt, True, True), (3, 2)
        )
        np.testing.assert_allclose(p_txt, expected, atol=0, rtol=0)
        p_row = base.copy()
        self.assertEqual(shared.alignProjectionRows(text, ref_rows, p_row, True), (3, 2))
        np.testing.assert_allclose(p_row, expected, atol=0, rtol=0)

        # Error or disallowed ambiguous fallback leaves P unmodified
        for bad_bim, allow in (
            ("".join(bim_lines), False),
            ("".join(bim_lines[:5] + ["1 rs6 0 600 A G\n"]), True),
            ("".join(bim_lines[:5] + ["1 rs6 0 600\n"]), True),
        ):
            p_chk = base.copy()
            self.assertIsNone(shared.alignProjectionText(text, bad_bim, p_chk, True, allow))
            np.testing.assert_array_equal(p_chk, base)

        with tempfile.TemporaryDirectory() as dr:
            pfx = Path(dr) / "panel"
            (Path(dr) / "panel.bim").write_text("".join(bim_lines), encoding="utf-8")
            proj = Path(dr) / "ref.P"
            proj.write_text("SNP A1 A2 P1 P2\n" + text, encoding="utf-8")
            with (
                open(proj, "r", encoding="utf-8") as src,
                patch.object(
                    shared, "alignProjectionText", wraps=shared.alignProjectionText
                ) as spy_text,
            ):
                head = utils._readTextHeader(src)
                got, flips, amb, pops = utils._readProjection(
                    src, head, 6, 2, None, True, ref_src={"bfile": str(pfx)}
                )
            spy_text.assert_called_once()
            np.testing.assert_allclose(got, expected, atol=0, rtol=0)
            self.assertEqual((flips, amb, pops), (3, 2, ("P1", "P2")))
            with (
                open(proj, "r", encoding="utf-8") as src,
                patch.object(
                    shared, "alignProjectionRows", wraps=shared.alignProjectionRows
                ) as spy_rows,
            ):
                head = utils._readTextHeader(src)
                got_rows, flips_r, amb_r, pops_r = utils._readProjection(
                    src, head, 6, 2, ref_rows, True
                )
            spy_rows.assert_called_once()
            np.testing.assert_allclose(got_rows, expected, atol=0, rtol=0)
            self.assertEqual((flips_r, amb_r, pops_r), (3, 2, ("P1", "P2")))
            with open(proj, "r", encoding="utf-8") as src:
                head = utils._readTextHeader(src)
                with self.assertRaisesRegex(ValueError, "Strand-ambiguous projection variant rs5"):
                    utils._readProjection(src, head, 6, 2, None, False, ref_src={"bfile": str(pfx)})

            # One non-fast block falls back without disabling alignProjectionText on later blocks
            mixed_proj = Path(dr) / "mixed.P"
            mixed_text = (
                "SNP A1 A2 P1 P2\n"
                "rs1 A G 2e-1 8e-1\n"
                "rs2 G A 0.3000000000 0.7000000000\n"
                "rs3 T C 0.4000000000 0.6000000000\n"
                "rs4 C T 0.1000000000 0.9000000000\n"
                "rs5 T A 0.2500000000 0.7500000000\n"
                "rs6 C G 0.3500000000 0.6500000000\n"
            )
            mixed_proj.write_text(mixed_text, encoding="utf-8")
            with (
                patch.object(defaults, "PROJECTION_BLOCK_BYTES", 32),
                patch.object(
                    shared, "alignProjectionText", wraps=shared.alignProjectionText
                ) as fast_align,
                patch.object(utils, "_alignProjection", wraps=utils._alignProjection) as slow_align,
                open(mixed_proj, "r", encoding="utf-8") as src,
            ):
                head = utils._readTextHeader(src)
                got2, flips2, amb2, _ = utils._readProjection(
                    src, head, 6, 2, None, True, ref_src={"bfile": str(pfx)}
                )
            self.assertGreaterEqual(fast_align.call_count, 1)
            self.assertGreaterEqual(slow_align.call_count, 1)
            np.testing.assert_allclose(got2, expected, atol=0, rtol=0)
            self.assertEqual((flips2, amb2), (3, 2))

    def test_beagle_subnormals_supervision_overflow_and_bucket_symlinks(self):
        # Negative underflowing Beagle values are rejected while positive subnormals normalize
        out = np.zeros((1, 1, 3), dtype=np.float32)
        for bad in (b"m1 A G -1e-309 0.5 0.5\n", b"m1 A G -1e-400 0.5 0.5\n"):
            self.assertEqual(shared.parseLikelihoodBatch(out, (bad,)), 1)
        self.assertEqual(shared.parseLikelihoodBatch(out, (b"m1 A G 1e-312 2e-312 7e-312\n",)), 0)
        np.testing.assert_allclose(out[0, 0], [0.1, 0.2, 0.7], atol=1e-6)

        # Annotated supervision rejects out-of-int64 labels with ValueError, not OverflowError
        with tempfile.TemporaryDirectory() as dr:
            sup = Path(dr) / "sup.txt"
            sup.write_text("FID IID POP\nf1 i1 999999999999999999999999\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid annotated supervision row"):
                utils.readSupervision(sup, 1, rows=[("f1", "i1")])

            # Symlink-aliased BED files are rejected even when reported on a bucket mount
            p1 = Path(dr) / "a"
            p2 = Path(dr) / "b"
            writePlink(p1, np.zeros((4, 3), dtype=np.uint8))
            os.symlink(f"{p1}.bed", f"{p2}.bed")
            shutil.copyfile(f"{p1}.bim", f"{p2}.bim")
            shutil.copyfile(f"{p1}.fam", f"{p2}.fam")
            with patch.object(utils, "_bucketPath", return_value=True):
                with self.assertRaisesRegex(ValueError, "distinct files"):
                    utils.readPlink([str(p1), str(p2)])

            # Embedded NUL in Beagle rows is rejected instead of truncating trailing garbage
            nul_row = b"m1 A G 0.2 0.3 0.5\n\x00garbage"
            self.assertEqual(shared.parseLikelihoodLine(out[0], nul_row), 1)
            self.assertEqual(shared.parseLikelihoodBatch(out, (nul_row,)), 1)

            # Non-NPZ files report Invalid checkpoint file instead of NumPy's pickle error
            bad_ckpt = Path(dr) / "manifest.json"
            bad_ckpt.write_text('{"version": 1}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint file"):
                app.loadCheckpoint(bad_ckpt, 2, 2, 2, "unsupervised", 42)

            # Failed os.fdopen closes the raw descriptor and removes the temp file
            fd, tmp = utils._tempFile(Path(dr) / "out.txt")
            with (
                patch.object(utils.os, "fdopen", side_effect=MemoryError("oom")),
                self.assertRaises(MemoryError),
            ):
                utils._fdopenTemp(fd, tmp, "w")
            self.assertFalse(os.path.exists(tmp))
            with self.assertRaises(OSError):
                os.fstat(fd)

            # Bool threads and invalid output matrix dimensions/chunks are rejected cleanly
            from fastmixture2.main import setThreads

            with self.assertRaisesRegex(ValueError, "at least one thread"):
                setThreads(True)
            with self.assertRaisesRegex(ValueError, "chunk size must be positive"):
                utils.saveQ(Path(dr) / "bad.Q", np.ones((2, 2)), chunk=0)
            with self.assertRaisesRegex(ValueError, "two-dimensional"):
                utils.saveQ(Path(dr) / "bad.Q", np.ones((2, 2, 1)), rows=[("f1", "i1")])

            # Cached Beagle metadata rejects whitespace inside tab-delimited tokens
            c_pth = Path(dr) / "gl.npy"
            c_pth.write_bytes(b"x")
            m_pth = Path(dr) / "gl.npy.meta"
            m_pth.write_text("S1\nrs1 bad\tA\tG\n", encoding="utf-8")
            key = utils._likelihoodCacheKey(c_pth)
            saved = {**key, "metadata": utils._likelihoodCacheKey(m_pth)}
            self.assertFalse(
                utils._readCachedBeagleMeta(str(c_pth), key, BytesIO(), [], 1, 1, None, saved)
            )

    def test_bom_symlinks_batch_validation_and_long_basename_guards(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            rng = np.random.default_rng(2028)
            geno = rng.integers(0, 3, (12, 6), dtype=np.uint8)
            pfx = root / "bom"
            writePlink(pfx, geno)

            # UTF-8 BOM in .fam, .bim, .pop, and .P parses cleanly without breaking chromosomes
            fam_raw = pfx.with_suffix(".fam").read_text(encoding="utf-8")
            bim_raw = pfx.with_suffix(".bim").read_text(encoding="utf-8")
            pfx.with_suffix(".fam").write_text(fam_raw, encoding="utf-8-sig")
            pfx.with_suffix(".bim").write_text(bim_raw, encoding="utf-8-sig")
            G, _, M, N = utils.readPlink(pfx)
            self.assertEqual((M, N), (12, 6))
            bim_lines = list(utils._bimLines(pfx))
            self.assertEqual(len(bim_lines), 12)
            self.assertFalse(bim_lines[0].startswith("\ufeff"))

            pop_bom = root / "bom.pop"
            pop_bom.write_text("1\n2\n0\n1\n2\n0\n", encoding="utf-8-sig")
            y, _ = utils.readSupervision(pop_bom, 6, 2)
            np.testing.assert_array_equal(y, [1, 2, 0, 1, 2, 0])

            # Single-row N-column plain supervision file is rejected
            pop_row = root / "row.pop"
            pop_row.write_text("1 2 0 1 2 0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sample count"):
                utils.readSupervision(pop_row, 6, 2)

            # Plain and annotated projection files with UTF-8 BOM load cleanly
            P_ref = rng.uniform(0.1, 0.9, (12, 2))
            p_plain = root / "plain_bom.P"
            utils.saveP(p_plain, P_ref)
            p_plain.write_text(p_plain.read_text(encoding="utf-8"), encoding="utf-8-sig")
            P_got, _, _, _ = utils.readProjection(p_plain, 12, 2)
            np.testing.assert_allclose(P_got, P_ref, atol=1e-9, rtol=0.0)

            # Symlinked output paths resolve to the exact same transaction and .fit.npz paths
            real_dir = root / "real_out"
            real_dir.mkdir()
            link_dir = root / "link_out"
            os.symlink(real_dir, link_dir)
            self.assertEqual(
                app._transactionPath(link_dir / "fit.K2.s1.Q"),
                app._transactionPath(real_dir / "fit.K2.s1.Q"),
            )
            self.assertEqual(
                app._batchFitCheckpointPath(link_dir / "batch.ckpt"),
                app._batchFitCheckpointPath(real_dir / "batch.ckpt"),
            )

            # Unsupported ZIP compression method in checkpoint raises ValueError cleanly
            bad_zip = root / "unsupported.ckpt"
            app.saveCheckpoint(bad_zip, P_ref, np.full((6, 2), 0.5), -10.0, 1, "unsupervised", 1)
            raw_zip = bytearray(bad_zip.read_bytes())
            # Patch first entry's compression method (LFH +8, CDH +10) to unsupported method 99
            raw_zip[8:10] = (99).to_bytes(2, "little")
            cd_pos = raw_zip.index(b"PK\x01\x02")
            raw_zip[cd_pos + 10 : cd_pos + 12] = (99).to_bytes(2, "little")
            bad_zip.write_bytes(raw_zip)
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint file"):
                app.loadCheckpoint(bad_zip, 12, 6, 2, "unsupervised", 1)

            # Thread count and CV fold count reject values exceeding signed 32-bit int
            from fastmixture2.main import setThreads

            with self.assertRaisesRegex(ValueError, "2147483647"):
                setThreads(1 << 31)
            with self.assertRaisesRegex(ValueError, "2147483647"):
                app._validateArgs(
                    buildParser().parse_args(
                        ["--bfile", str(pfx), "-k", "2", "--threads", str(1 << 31)]
                    )
                )
            with self.assertRaisesRegex(ValueError, "32-bit"):
                kernels.maskFold(G, 0, 1 << 31, 0)
            with self.assertRaisesRegex(ValueError, "fold"):
                kernels._validateFold({**G, "fold": 0, "folds": 1 << 31, "seed": 0}, "Fold")

            # Deferred batch manifest preserves prior checkpoint if Fit 1 fails validation
            b_ckpt = root / "batch.ckpt"
            fit_ckpt = Path(app._batchFitCheckpointPath(b_ckpt))
            b_ckpt.write_text('{"sentinel": true}\n', encoding="utf-8")
            fit_ckpt.write_bytes(b"keep-me")
            bad_pop = root / "bad_k.pop"
            bad_pop.write_text("1\n2\n3\n1\n2\n3\n", encoding="utf-8")
            b_args = buildParser().parse_args(
                [
                    "--bfile",
                    str(pfx),
                    "-k",
                    "2",
                    "3",
                    "--seed",
                    "1",
                    "--threads",
                    "1",
                    "--iter",
                    "2",
                    "--supervised",
                    str(bad_pop),
                    "--checkpoint",
                    str(b_ckpt),
                    "--out",
                    str(root / "bfail"),
                ]
            )
            with redirect_stdout(StringIO()), self.assertRaises(ValueError):
                app.main(b_args)
            self.assertEqual(b_ckpt.read_text(encoding="utf-8"), '{"sentinel": true}\n')
            self.assertEqual(fit_ckpt.read_bytes(), b"keep-me")

            # Resuming an already-completed batch removes any orphaned .fit.npz file
            b_done = root / "done.ckpt"
            b_done_fit = Path(app._batchFitCheckpointPath(b_done))
            run_args = buildParser().parse_args(
                [
                    "--bfile",
                    str(pfx),
                    "-k",
                    "2",
                    "3",
                    "--seed",
                    "1",
                    "--threads",
                    "1",
                    "--iter",
                    "2",
                    "--checkpoint",
                    str(b_done),
                    "--out",
                    str(root / "bdone"),
                ]
            )
            with redirect_stdout(StringIO()):
                app.main(run_args)
            b_done_fit.write_bytes(b"orphan")
            res_args = buildParser().parse_args(
                [
                    "--bfile",
                    str(pfx),
                    "-k",
                    "2",
                    "3",
                    "--seed",
                    "1",
                    "--threads",
                    "1",
                    "--iter",
                    "2",
                    "--resume",
                    str(b_done),
                    "--out",
                    str(root / "bdone"),
                ]
            )
            with redirect_stdout(StringIO()):
                app.main(res_args)
            self.assertFalse(b_done_fit.exists())

            # Single-stage matrix output succeeds with a 195-character output basename
            long_out = root / ("x" * 195)
            long_args = buildParser().parse_args(
                [
                    "--bfile",
                    str(pfx),
                    "-k",
                    "2",
                    "--seed",
                    "1",
                    "--threads",
                    "1",
                    "--iter",
                    "2",
                    "--out",
                    str(long_out),
                ]
            )
            with redirect_stdout(StringIO()):
                app.main(long_args)
            self.assertTrue(Path(f"{long_out}.K2.s1.Q").exists())
            self.assertTrue(Path(f"{long_out}.K2.s1.P").exists())


if __name__ == "__main__":
    unittest.main()
