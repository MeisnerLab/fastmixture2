"""Regression tests for adversarial io."""

__author__ = "Jonas Meisner"

import gzip
import json
import os
import shutil
import tempfile
import unittest
import weakref
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import _unpack, packGenotypes, writeBeagle, writePlink

from fastmixture2 import defaults, em, functions, gpu, kernels, shared, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Write one valid small Beagle source
def _writeBeagle(pth, M=4, N=3):
    with gzip.open(pth, "wt") as out:
        labels = " ".join(f"i{i} i{i} i{i}" for i in range(N))
        out.write(f"marker allele1 allele2 {labels}\n")
        vals = " ".join("0.8 0.1 0.1" for _ in range(N))
        for j in range(M):
            out.write(f"m{j} A C {vals}\n")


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
                self.kind.side_effect = lambda p: {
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
        self.kind.side_effect = lambda p: "ext4" if p == local else "fuse.gcsfuse"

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

    def test_working_scratch_does_not_probe_unneeded_fallbacks(self):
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

    def test_unavailable_working_and_system_directories_allow_home_fallback(self):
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

    def test_insufficient_capacity_fails_before_creating_a_file(self):
        self.space.return_value.free = 0
        with self.assertRaisesRegex(OSError, "No usable scratch storage.*GiB.*insufficient space"):
            utils._scratchFile(1 << 30, {"scratch": self.dirs["analysis"]})
        self.create.assert_not_called()

    def test_failed_log_closes_the_scratch_file(self):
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
        self.kind.side_effect = lambda p: "fuse dxfuse" if p.endswith(".bed") else "ext4 disk"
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
        self.kind.side_effect = lambda p: "fuse.gcsfuse" if p == self.dirs["configured"] else "ext4"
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
        self.kind.side_effect = lambda p: "tmpfs" if p == self.dirs["configured"] else "ext4"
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
            self.kind.side_effect = lambda p: (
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
        self.kind.side_effect = lambda p: "fuse dxfuse" if p.endswith(".bed") else "ext4 disk"
        self.space.return_value = SimpleNamespace(free=0)
        with (
            patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0),
            patch.object(shared, "inspectPackedRows", side_effect=AssertionError("Scanned input")),
            self.assertRaisesRegex(OSError, "No usable scratch storage.*insufficient space"),
        ):
            utils.readPlink(pfx, run={"scratch": self.dirs["analysis"]})
        self.create.assert_not_called()
        with (
            patch.object(utils, "_bucketPath", side_effect=lambda p: str(p) == str(cache)),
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

        with patch.object(utils, "_bucketPath", side_effect=lambda p: str(p) == str(cache)):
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
                    patch.object(utils, "_writeBeagleData", wraps=utils._writeBeagleData) as parse,
                    redirect_stdout(StringIO()) as console,
                ):
                    G, _, M, N, cached = utils.readBeagle(
                        src, cache, run={"scratch": self.dirs["analysis"], "log": lines.append}
                    )
                self.assertEqual(cached, version is not None)
                self.assertEqual(parse.call_count, int(version is None))
                self.assertEqual((M, N), (4, 3))
                copy.assert_called_once()
                buffers = [c for c in alloc.call_args_list if c.args[1:] == (np.uint8,)]
                self.assertTrue(buffers)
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

            def write(x):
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
                        side_effect=lambda p: str(p).endswith(".bed") or str(p) == str(cache),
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
        )
        for kind, bucket in cases:
            gl = kind in ("beagle", "cache", "info", "snapshot", "identifiers")
            cached = kind in ("cache", "snapshot", "identifiers")
            cloud = kind in ("snapshot", "identifiers")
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
                opt = ["--beagle" if gl else "--bfile", str(src)]
                opt += ["--K", "1", "--iter", "1", "--out", str(out)]
                args = buildParser().parse_args(
                    opt
                    + (["--checkpoint", str(out) + ".ckpt"] if checkpoint else [])
                    + (["--gpu"] if device else [])
                    + (["--gl-cache", str(cache)] if cached else [])
                    + (["--write-info"] if kind in ("info", "identifiers") else [])
                )
                pth = cache if cached else src if gl else src.with_suffix("." + kind)
                snapshot = bucket and kind in ("bed", "beagle", "snapshot", "identifiers")
                data, st = (None, None) if gl else (pth.read_bytes(), pth.stat())

                def fit(G, P, Q, _nrm, _y, run, fixed=False):
                    if snapshot:
                        pth.unlink()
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
                            side_effect=lambda p: (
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

            ### Interrupt after writing part of the staged output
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

    def test_readonly_likelihood_validation_rejects_nonfinite_values(self):
        for bad in (np.nan, np.inf, -np.inf):
            L = np.array([[[0.5, 0.25, 0.25]]], dtype=np.float32)
            L[0, 0, 0] = bad
            L.flags.writeable = False
            self.assertFalse(shared.validLikelihoods(L))
            with self.assertRaisesRegex(ValueError, "finite normalized"):
                kernels.likelihoodData(L)

    def test_corrupt_likelihood_cache_is_not_reused(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle, cache = root / "tiny.beagle.gz", root / "tiny.gl.npy"
            _writeBeagle(beagle)
            G, _, _, _, cached = utils.readBeagle(beagle, cache)
            self.assertFalse(cached)
            del G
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

            # A valid NPZ container is not a valid mmap-ready cache
            with open(cache, "wb") as out:
                np.savez(out, data=np.zeros((4, 3, 3), dtype=np.float32))
            G, _, _, _, cached = utils.readBeagle(beagle, cache)
            self.assertFalse(cached)
            self.assertTrue(shared.validLikelihoods(G["data"]))

    def test_likelihood_cache_rebuilds_after_dimension_overflow(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle, cache = root / "tiny.beagle.gz", root / "tiny.gl.npy"
            _writeBeagle(beagle)
            G, _, _, _, _ = utils.readBeagle(beagle, cache)
            expected = G["data"].copy()
            del G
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

    def test_likelihood_cache_metadata_rejects_replaced_data(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle, cache = root / "tiny.beagle.gz", root / "tiny.gl.npy"
            _writeBeagle(beagle)
            G, _, _, _, cached = utils.readBeagle(beagle, cache)
            self.assertFalse(cached)
            del G

            L = np.full((4, 3, 3), np.float32(1 / 3), dtype=np.float32)
            with open(cache, "wb") as out:
                np.save(out, L)
            self.assertIs(utils._openLikelihoodCache(cache, utils._beagleKey(beagle)), None)

    def test_beagle_source_change_during_parse_is_rejected(self):
        with tempfile.TemporaryDirectory() as dr:
            beagle = Path(dr) / "tiny.beagle.gz"
            _writeBeagle(beagle)
            src = utils._beagleKey(beagle)
            changed = {**src, "mtime_ns": src["mtime_ns"] + 1}
            calls = 0

            ### Return the changed identity after the initial source snapshot
            def key(_pth):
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

    def test_output_paths_cannot_alias_inputs(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle = root / "tiny.beagle.gz"
            _writeBeagle(beagle)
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

    def test_resumed_checkpoint_can_remain_the_active_checkpoint(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            beagle, ckpt = root / "tiny.beagle.gz", root / "fit.npz"
            _writeBeagle(beagle)
            ckpt.touch()
            args = parser.parse_args(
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
            app._validatePaths(args, root / "q", root / "p", root / "se", root / "log", None)

    def test_plink_row_validation_precedes_bed_decoding(self):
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

    def test_plink_metadata_validates_unicode_block_boundaries_and_line_endings(self):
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
        with tempfile.TemporaryDirectory() as dr:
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

    def test_initialization_rejects_oversized_kernel_dimensions(self):
        with self.assertRaisesRegex(ValueError, "signed 32-bit kernel limit"):
            utils.initializationMarkers(1 << 33, 10, np.random.default_rng(1))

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

            ### Capture the recomputed resumed likelihood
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

            ### Capture the deferred CUDA resume metadata
            def fit(_G, _P, _Q, _nrm, _y, run, fixed=False):
                seen.update(run)
                return {"like": -1.0, "iter": run["off"], "status": "converged"}

            with (
                patch("fastmixture2.gpu._loadCupy"),
                patch("fastmixture2.functions.hybridRun", side_effect=fit),
                redirect_stdout(StringIO()),
            ):
                app.main(args)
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

            ### Fail while appending the final runtime section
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

            def mountKind(pth):
                return "fuse.gcsfuse" if Path(pth).is_relative_to(bucket) else "ext4 disk"

            def fit(*args, **kw):
                self.assertCountEqual(bucket.iterdir(), files)
                self.assertEqual(len(list(scratch.glob("*/fit.K2.s42.log"))), 1)
                return {"like": -1.0, "iter": 0, "status": "converged"}

            copy = shutil.copyfile
            copies = {}

            def transfer(src, dst):
                src, dst = Path(src), Path(dst)
                self.assertEqual(src.parent.parent, scratch)
                self.assertEqual(dst.parent, bucket)
                self.assertTrue(all(pth.read_text() == old for pth in files))
                copies[src.name] = src.read_text()
                if fail and src.suffix == ".P":
                    dst.write_text("partial\n")
                    raise OSError("upload failed")
                copy(src, dst)

            for fail in (True, False):
                copies.clear()
                with (
                    self.subTest(fail=fail),
                    patch.dict(os.environ, {"TMPDIR": str(bucket), "SLURM_TMPDIR": str(scratch)}),
                    patch.object(utils, "_scratchKind", side_effect=mountKind),
                    patch.object(functions, "hybridRun", side_effect=fit),
                    patch.object(functions, "bootRun", return_value=np.zeros((3, 2))),
                    patch.object(shutil, "copyfile", side_effect=transfer),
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

    def test_grouped_output_publish_rolls_back_partial_commit(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            old = [root / f"old-{i}" for i in range(3)]
            new = [root / f"new-{i}" for i in range(3)]
            for i, pth in enumerate(old):
                pth.write_text(f"old {i}\n")
            for i, pth in enumerate(new):
                pth.write_text(f"new {i}\n")
            replace = os.replace

            ### Fail the second staged output replacement
            def fail(src, dst):
                if os.fspath(src) == os.fspath(new[1]) and os.fspath(dst) == os.fspath(old[1]):
                    raise OSError("publish failed")
                replace(src, dst)

            with (
                patch.object(app.os, "replace", side_effect=fail),
                self.assertRaisesRegex(OSError, "publish failed"),
            ):
                app._publishOutputs(list(zip(new, old)))
            self.assertEqual([pth.read_text() for pth in old], [f"old {i}\n" for i in range(3)])
            self.assertFalse(Path(app._transactionPath(old[0])).exists())

    def test_grouped_output_publish_retains_failed_recovery_file(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            old = [root / f"old-{i}" for i in range(3)]
            new = [root / f"new-{i}" for i in range(3)]
            for i, pth in enumerate(old):
                pth.write_text(f"old {i}\n")
            for i, pth in enumerate(new):
                pth.write_text(f"new {i}\n")
            replace = os.replace

            ### Fail the final staged output replacement
            def fail(src, dst):
                src, dst = Path(src), Path(dst)
                if src == new[2] and dst == old[2]:
                    raise OSError("publish failed")
                replace(src, dst)

            restore = app._restoreOutput

            ### Fail restoration of the middle output
            def failRestore(src, dst):
                if Path(dst) == old[1]:
                    raise OSError("restore failed")
                restore(src, dst)

            with (
                patch.object(app.os, "replace", side_effect=fail),
                patch.object(app, "_restoreOutput", side_effect=failRestore),
                self.assertRaisesRegex(OSError, "Recovery files"),
            ):
                app._publishOutputs(list(zip(new, old)))
            self.assertEqual(old[0].read_text(), "old 0\n")
            self.assertEqual(old[2].read_text(), "old 2\n")
            self.assertEqual(old[1].read_text(), "new 1\n")
            kept = list(root.glob(".old-1.*.rollback"))
            self.assertTrue(len(kept) == 1 and kept[0].read_text() == "old 1\n")
            transaction = app._transactionPath(old[0])
            app._recoverOutputs(transaction, old)
            self.assertEqual([pth.read_text() for pth in old], [f"old {i}\n" for i in range(3)])
            self.assertFalse(Path(transaction).exists())

    def test_output_transaction_rejects_invalid_states_without_changing_outputs(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            target, old = root / "fit.Q", root / ".fit.Q.saved.rollback"
            target.write_text("accepted\n")
            old.write_text("previous\n")
            txn = app._transactionPath(target)
            for state in (None, True, 1, [], {}, ["committed"], "invalid"):
                with self.subTest(state=state):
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

    def test_output_transaction_recovers_each_durable_state(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            target, stage = root / "fit.Q", root / "new.Q"
            target.write_text("old\n")
            transaction = app._transactionPath(target)

            for state in ("preparing", "publishing", "committed"):
                target.write_text("old\n")
                old = root / f".{target.name}.{state}.rollback"
                app._cloneOutput(target, old)
                dat = {
                    "version": app.OUTPUT_TRANSACTION_VERSION,
                    "state": state,
                    "files": [{"target": str(target), "backup": str(old), "original": True}],
                }
                app._writeTransaction(transaction, dat)
                if state != "preparing":
                    stage.write_text("new\n")
                    os.replace(stage, target)

                app._recoverOutputs(transaction, [target])
                expected = "new\n" if state == "committed" else "old\n"
                self.assertEqual(target.read_text(), expected)
                self.assertFalse(old.exists())
                self.assertFalse(Path(transaction).exists())

    def test_output_transaction_reports_retained_commit_files(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            target, stage = root / "fit.Q", root / "new.Q"
            target.write_text("old\n")
            stage.write_text("new\n")
            unlink = os.unlink

            ### Retain committed rollback files during cleanup
            def fail(pth):
                if os.fspath(pth).endswith(".rollback"):
                    raise PermissionError("busy")
                unlink(pth)

            err = StringIO()
            with patch.object(app.os, "unlink", side_effect=fail), redirect_stderr(err):
                app._publishOutputs([(stage, target)])
            self.assertEqual(target.read_text(), "new\n")
            self.assertIn("recovery files remain", err.getvalue())
            transaction = app._transactionPath(target)
            self.assertTrue(Path(transaction).exists())
            app._recoverOutputs(transaction, [target])
            self.assertFalse(Path(transaction).exists())

    def test_output_transaction_retries_recovered_cleanup(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            old = [root / f"old-{i}" for i in range(2)]
            new = [root / f"new-{i}" for i in range(2)]
            for i, pth in enumerate(old):
                pth.write_text(f"old {i}\n")
            for i, pth in enumerate(new):
                pth.write_text(f"new {i}\n")
            replace, unlink = os.replace, os.unlink

            ### Fail the second staged replacement
            def failReplace(src, dst):
                if Path(src) == new[1] and Path(dst) == old[1]:
                    raise OSError("publish failed")
                replace(src, dst)

            ### Retain rollback files during recovery cleanup
            def failUnlink(pth):
                if os.fspath(pth).endswith(".rollback"):
                    raise PermissionError("busy")
                unlink(pth)

            with (
                patch.object(app.os, "replace", side_effect=failReplace),
                patch.object(app.os, "unlink", side_effect=failUnlink),
                self.assertRaisesRegex(OSError, "Recovery files"),
            ):
                app._publishOutputs(list(zip(new, old)))

            transaction = app._transactionPath(old[0])
            self.assertEqual(app._readTransaction(transaction, old)["state"], "recovered")
            with patch.object(app, "_restoreOutput", side_effect=AssertionError("replayed")):
                app._recoverOutputs(transaction, old)
            self.assertEqual([pth.read_text() for pth in old], [f"old {i}\n" for i in range(2)])
            self.assertFalse(Path(transaction).exists())

    def test_output_transaction_requires_regular_staged_files(self):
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

    def test_output_transaction_accepts_mode_superset_during_publish(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            q, p, se, log = (root / f"fit.{name}" for name in ("Q", "P", "Q_se", "log"))
            transaction = app._transactionPath(q)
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
                transaction,
                {"version": app.OUTPUT_TRANSACTION_VERSION, "state": "committed", "files": rows},
            )
            q_new, log_new = root / "new.Q", root / "new.log"
            q_new.write_text("projection\n")
            log_new.write_text("projection\n")
            app._publishOutputs([(q_new, q), (log_new, log)], (q, p, se, log))
            self.assertTrue(q.read_text() == log.read_text() == "projection\n")
            self.assertEqual(p.read_text(), "committed\n")
            self.assertFalse(Path(transaction).exists())

    def test_output_transaction_publishes_optional_tombstones(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            q, p, se, log = (root / f"fit.{name}" for name in ("Q", "P", "Q_se", "log"))
            for pth in (q, p, se, log):
                pth.write_text("old\n")
            q_new, log_new = root / "new.Q", root / "new.log"
            q_new.write_text("new Q\n")
            log_new.write_text("new log\n")
            app._publishOutputs(
                [(q_new, q), (None, p), (None, se), (log_new, log)], (q, p, se, log)
            )
            self.assertEqual(q.read_text(), "new Q\n")
            self.assertEqual(log.read_text(), "new log\n")
            self.assertTrue(not p.exists() and (not se.exists()))

    def test_all_zero_supervision_is_rejected(self):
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

    def test_supervision_rejects_more_than_128_components(self):
        args = buildParser().parse_args(
            ["--beagle", "missing.gz", "-k", "129", "--supervised", "missing.pop"]
        )
        with self.assertRaisesRegex(ValueError, "K=1..128"):
            app._validateArgs(args)

    def test_cuda_availability_is_checked_before_input_identity(self):
        args = buildParser().parse_args(["--beagle", "missing.gz", "-k", "2", "--gpu"])
        with (
            patch.object(app, "_validateArgs"),
            patch.object(gpu, "_loadCupy", side_effect=ValueError("no CUDA")),
            patch.object(app, "inputKey", side_effect=AssertionError("input inspected")),
            self.assertRaisesRegex(ValueError, "no CUDA"),
        ):
            app.main(args)

    def test_genotype_storage_requires_exact_positive_dimensions(self):
        for B, N in ((np.empty((0, 1), dtype=np.uint8), 1), (np.empty((1, 0), dtype=np.uint8), 0)):
            with self.assertRaisesRegex(ValueError, "dimensions must be positive"):
                kernels.packedGenotypes(B, N)
        for shape in ((0, 1, 3), (1, 0, 3)):
            with self.assertRaisesRegex(ValueError, "dimensions must be positive"):
                kernels.likelihoodData(np.empty(shape, dtype=np.float32))

    def test_cpu_estimators_reject_decoded_arrays(self):
        G = np.zeros((8, 6), dtype=np.uint8)
        P, Q, nrm = np.full((8, 2), 0.5), np.full((6, 2), 0.5), np.full(6, 16.0)
        rng = np.random.default_rng(37)
        for call in (
            lambda: kernels.validateStorage(G),
            lambda: functions.sqpRun(G, P, Q, nrm, None, {"iter": 1}),
            lambda: functions.hybridRun(G, P, Q, nrm, None, {"iter": 1}),
            lambda: utils.initializeUnsupervised(G, 2, rng),
        ):
            with self.assertRaisesRegex(
                ValueError, "requires packed genotype or likelihood storage"
            ):
                call()

    def test_packed_validation_keeps_dimensions_and_cv_metadata_checked(self):
        G = packGenotypes(np.zeros((8, 6), dtype=np.uint8))
        for samples in (0, 9, True, 6.0):
            with self.subTest(samples=samples):
                X = dict(G, samples=samples)
                with self.assertRaisesRegex(ValueError, "sample count"):
                    kernels.validateStorage(X)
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

    def test_shared_native_source_has_no_process_abort(self):
        src = Path(__file__).parents[1] / "fastmixture2" / "shared.pyx"
        text = src.read_text()
        self.assertNotIn("abort(", text)
        self.assertNotIn("cimport abort", text)
        self.assertIn('raise MemoryError("Unable to allocate shared kernel workspace")', text)

    def test_native_workspace_overflow_raises_before_writing(self):
        B = np.zeros((1, 1), dtype=np.uint8)
        P = np.full((1, 2), 0.5)
        Q = P.copy()
        P1 = np.full_like(P, -7.0)
        T = P1.copy()
        n = np.full(1, -7.0)
        N = np.iinfo(np.intp).max

        # Exercise the allocation guards without allocating oversized arrays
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

    def test_native_em_dimension_error_propagates(self):
        B = np.zeros((1, 1), dtype=np.uint8)
        P = np.full((1, 2), 0.5)
        for N in (0, -1):
            with self.subTest(N=N):
                with self.assertRaisesRegex(ValueError, "EM dimensions must be positive"):
                    em.accelPacked(B, P, P.copy(), P, P.copy(), N)


if __name__ == "__main__":
    unittest.main()
