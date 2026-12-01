"""Regression tests for the command-line workflow and distribution wheels."""

__author__ = "Jonas Meisner"

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import weakref
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import run_tests
from helpers import (
    _unpack,
    makeEmFixture,
    makeFixture,
    makeLikelihoodFixture,
    packGenotypes,
    threadLimit,
    writeBeagle,
    writePlink,
)
from validate_distribution import _EXTENSIONS, _PKG_FILES, _expectedRequires, _validateWheel

from fastmixture2 import __version__, defaults, functions, gpu, kernels, plink, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import THREAD_ENV, buildParser

M, N, K, G, P, Q = makeFixture()


### Check command-line settings, workflows, and outputs
class CliTest(unittest.TestCase):
    def test_version_matches_installed_metadata_and_cli(self):
        self.assertEqual(version("fastmixture2"), __version__)
        res = subprocess.run(
            [sys.executable, "-m", "fastmixture2.main", "--version"],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(res.stdout, f"fastmixture2 v{__version__}\n")
        self.assertEqual(res.stderr, "")

    def test_published_files_follow_umask_on_creation_and_replacement(self):
        code = """
import json
import os
import stat
import sys
from pathlib import Path

from fastmixture2.main import main

root = Path(sys.argv[1])
mask = int(sys.argv[2], 8)
os.umask(mask)
mode = 0o666 & ~mask
other = 0o600 if mode != 0o600 else 0o644
saved = {}
for gl in (False, True):
    out = root / ("gl" if gl else "called")
    ckpt = root / ("gl.npz" if gl else "called.npz")
    src = root / ("panel.gz" if gl else "panel")
    args = [
        "--beagle" if gl else "--bfile", str(src), "--K", "1", "--threads", "1",
        "--iter", "1", "--bootstrap", "2", "--bootstrap-block", "4",
        "--bootstrap-iter", "1", "--checkpoint", str(ckpt), "--out", str(out),
    ]
    files = [Path(f"{out}.K1.s42.{ext}") for ext in ("Q", "P", "Q_se", "log")]
    files.append(ckpt)
    if gl:
        args.append("--save-gl-cache")
        files += [Path(f"{out}.gl.npy{ext}") for ext in ("", ".json", ".freq.npy")]
    for i in range(2):
        if i:
            for pth in files:
                pth.chmod(other)
            if gl:
                Path(f"{out}.gl.npy.json").unlink()
        main(args)
        saved.update({pth.name: stat.S_IMODE(pth.stat().st_mode) for pth in files})
        assert all(saved[pth.name] == mode for pth in files), saved

from fastmixture2 import fastmixture2 as app

txn = root / "permissions.transaction"
for i in range(2):
    if i:
        txn.chmod(other)
    app._writeTransaction(str(txn), {})
    saved[txn.name] = stat.S_IMODE(txn.stat().st_mode)
    assert saved[txn.name] == mode, saved
txn.unlink()
assert not any(pth.name.startswith(".") for pth in root.iterdir())
print(json.dumps(saved, sort_keys=True))
"""
        for mask in (0o022, 0o002, 0o077):
            with self.subTest(mask=oct(mask)), tempfile.TemporaryDirectory() as dr:
                root = Path(dr)
                writePlink(root / "panel", G[:24, :8])
                _, gl, _, _ = makeLikelihoodFixture(M=24, N=8, K=3)
                writeBeagle(root / "panel.gz", gl["data"])
                res = subprocess.run(
                    [sys.executable, "-c", code, dr, f"{mask:o}"],
                    text=True,
                    capture_output=True,
                    check=True,
                )
                modes = json.loads(res.stdout.splitlines()[-1])
                self.assertEqual(len(modes), 14)
                self.assertEqual(set(modes.values()), {0o666 & ~mask})

    def test_component_bounds_and_integer_validation(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            panel, gl, ref = root / "panel", root / "panel.gz", root / "reference"
            for p in (gl, ref, *(Path(f"{panel}.{ext}") for ext in ("bed", "bim", "fam"))):
                p.touch()
            for src, path in (("--bfile", panel), ("--beagle", gl)):
                modes = (
                    [],
                    ["--supervised", str(ref)],
                    ["--projection", str(ref)],
                    ["--cv", "2"],
                    ["--cv", "2", "--exact-cv"],
                    ["--bootstrap", "2", "--bootstrap-block", "10"],
                )
                for mode in modes:
                    for cuda in (False, True):
                        for k in (0, 1, 2, 128, 129):
                            args = parser.parse_args(
                                [src, str(path), "--K", str(k)] + mode + (["--gpu"] if cuda else [])
                            )
                            with self.subTest(src=src, mode=mode, cuda=cuda, K=k):
                                if k in (0, 129):
                                    with (
                                        patch.object(app.os.path, "isfile") as read,
                                        self.assertRaisesRegex(ValueError, "K=1..128"),
                                    ):
                                        app._validateArgs(args)
                                    read.assert_not_called()
                                else:
                                    app._validateArgs(args)

        for k in (1, np.int32(1), 2, np.int32(2), np.int64(128), np.uint64(128)):
            with self.subTest(K=k):
                self.assertEqual(defaults.validateK(k), int(k))
        for k in (True, np.bool_(True), 2.0, np.float64(128), float("nan"), "3", 0, 129):
            with self.subTest(K=k), self.assertRaisesRegex(ValueError, "K=1..128"):
                defaults.validateK(k)

    def test_require_cuda_rejects_skipped_tests(self):
        def skipped():
            raise unittest.SkipTest("CUDA became unavailable")

        for required in (False, True):
            args = ["run_tests.py"] + (["--require-cuda"] if required else [])
            suite = unittest.TestSuite([unittest.FunctionTestCase(skipped)])
            out, err = StringIO(), StringIO()
            with (
                self.subTest(required=required),
                patch.object(sys, "argv", args),
                patch.object(run_tests, "setThreads"),
                patch.object(run_tests.unittest.defaultTestLoader, "discover", return_value=suite),
                patch("fastmixture2.gpu._loadCupy"),
                redirect_stdout(out),
                redirect_stderr(err),
                self.assertRaises(SystemExit) as res,
            ):
                run_tests.main()
            self.assertEqual(res.exception.code, int(required))
            self.assertEqual(
                "Required CUDA validation has skipped tests" in err.getvalue(), required
            )

    def test_cli_and_workflow_set_threads_before_numerical_imports(self):
        cli_code = """
import os
import sys
import types

from fastmixture2 import main as cli

app = types.ModuleType("fastmixture2.fastmixture2")

def run(_args):
    vals = [os.environ[key] for key in cli.THREAD_ENV]
    print(
        int("numpy" in sys.modules),
        *vals,
        os.environ["OMP_DYNAMIC"],
        os.environ["MKL_DYNAMIC"],
        int("MKL_DOMAIN_NUM_THREADS" in os.environ),
    )

app.main = run
sys.modules["fastmixture2.fastmixture2"] = app
import fastmixture2
fastmixture2.fastmixture2 = app
cli.main(["--bfile", "panel", "--K", "3", "--threads", "7"])
"""
        workflow_code = """
import os
import sys

from fastmixture2.main import THREAD_ENV, buildParser
from fastmixture2 import fastmixture2

cfg = buildParser().parse_args(["--bfile", "missing-panel", "--K", "3", "--threads", "5"])
try:
    fastmixture2.main(cfg)
except FileNotFoundError:
    pass
print(int("numpy" in sys.modules), *(os.environ[key] for key in THREAD_ENV))
"""
        env = os.environ.copy()
        for key in THREAD_ENV:
            env[key] = "99"
        env["OMP_DYNAMIC"] = "TRUE"
        env["MKL_DYNAMIC"] = "TRUE"
        env["MKL_DOMAIN_NUM_THREADS"] = "MKL_BLAS=99"
        for name, code, want in (
            ("cli", cli_code, "0 " + " ".join(["7"] * len(THREAD_ENV)) + " FALSE FALSE 0"),
            ("workflow", workflow_code, "0 " + " ".join(["5"] * len(THREAD_ENV))),
        ):
            with self.subTest(entry=name):
                res = subprocess.run(
                    [sys.executable, "-c", code],
                    env=env,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                self.assertEqual(res.stdout.strip(), want)

    def test_production_settings_are_centralized(self):
        for m, expected in (
            (40_000, 40_000),
            (60_000, 50_000),
            (100_000, 50_000),
            (400_000, 50_000),
            (1_000_000, 50_000),
        ):
            self.assertEqual(defaults.initializationMarkerCount(m), expected)
        self.assertEqual(defaults.sqpMarkerChunk(1_000_000, 3), 65_536)
        for k in (1, 5, 10, 16, 17, 32, 33, 128):
            self.assertEqual(defaults.sqpSampleChunk(100_000, k), 16_384 if k <= 16 else 4_096)
            self.assertEqual(
                defaults.sqpSampleChunk(100_000, k, mapped=True), 16_384 if k <= 32 else 4_096
            )
            self.assertEqual(defaults.sqpSampleChunk(137, k), 137)
            self.assertEqual(defaults.sqpSampleChunk(100_000, k, 73), 73)
            n = defaults.sqpSampleChunk(1_000_000, k, 1_000_000)
            self.assertLessEqual(n * 8 * k * (k + 1), defaults.SQP_SAMPLE_WORKSPACE_BYTES)
        for k in (3, 16, defaults.K_MAX):
            chunk = defaults.sqpMarkerChunk(1_000_000, k)
            self.assertLessEqual(chunk * (k * k + k) * 8, defaults.SQP_MARKER_WORKSPACE_BYTES)
        self.assertEqual(defaults.gpuTileBytes(512 << 20), 128 << 20)
        self.assertEqual(defaults.gpuTileBytes(2 << 30), 256 << 20)
        self.assertEqual(defaults.gpuTileBytes(64 << 30), 512 << 20)
        self.assertEqual(defaults.gpuTileBytes(64 << 30, 64 << 20), 64 << 20)
        self.assertEqual(defaults.svdMarkerChunk(2_504), 4_096)
        self.assertLessEqual(
            defaults.svdMarkerChunk(500_000) * 500_000 * 4, defaults.SVD_WORKSPACE_BYTES
        )

        parser = buildParser()
        gl_args = parser.parse_args(["--beagle", "panel.gz", "--K", "3"])
        gl_cfg = app.methodInfo(gl_args, False, "unsupervised")
        self.assertIn("Objective: genotype marginal likelihood", gl_cfg)
        self.assertIn("Convergence: 10-iteration window | independent float64 EM check", gl_cfg)
        gpu_args = parser.parse_args(["--bfile", "panel", "--K", "3", "--gpu"])
        self.assertEqual(
            app.methodInfo(gpu_args, True, "unsupervised"),
            [
                "Input: Called genotypes",
                "Mode: Unsupervised",
                "Device: CUDA",
                "Initialization: SVD/ALS | <= 50000 SNPs | 10 power iterations",
            ],
        )
        gpu_args.K = 1
        self.assertIn(
            "Initialization: pooled frequencies | Q = 1",
            app.methodInfo(gpu_args, True, "unsupervised"),
        )
        gpu_args.resume = "fit.npz"
        self.assertIn("Initialization: checkpoint", app.methodInfo(gpu_args, True, "unsupervised"))
        proj_args = parser.parse_args(
            ["--bfile", "panel", "--K", "3", "--gpu", "--projection", "reference.P"]
        )
        self.assertEqual(
            app.methodInfo(proj_args, True, "projection"),
            ["Input: Called genotypes", "Mode: Projection", "Device: CUDA"],
        )
        boot_args = parser.parse_args(["--bfile", "panel", "--K", "3", "--bootstrap"])
        self.assertEqual(boot_args.bootstrap, 200)

    def test_atomic_checkpoint_roundtrip_preserves_accepted_state(self):
        with tempfile.TemporaryDirectory() as dr:
            path = Path(dr) / "fit.checkpoint.npz"
            app.saveCheckpoint(path, P, Q, -1234.5, 27, "unsupervised", 42)
            p, q, L, it = app.loadCheckpoint(path, M, N, K, "unsupervised", 42)
            np.testing.assert_array_equal(p, P)
            np.testing.assert_array_equal(q, Q)
            self.assertEqual((L, it), (-1234.5, 27))

            with self.assertRaisesRegex(ValueError, "Checkpoint inputs do not match the analysis"):
                app.loadCheckpoint(path, M, N, K, "unsupervised", 42, "different input")

            projection = Path(dr) / "projection.checkpoint.npz"
            app.saveCheckpoint(projection, P, Q, -1234.5, 27, "projection", 42)
            with np.load(projection, allow_pickle=False) as saved:
                self.assertNotIn("P", saved.files)
            p, q, L, it = app.loadCheckpoint(projection, M, N, K, "projection", 42)
            self.assertIs(p, None)
            np.testing.assert_array_equal(q, Q)
            self.assertEqual((L, it), (-1234.5, 27))
            self.assertEqual(len(list(Path(dr).iterdir())), 2)

    def test_cli_checkpoint_resume_skips_initialization_and_advances_iteration(self):
        geno = G[:80, :40]
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            prefix = Path(dr) / "tiny"
            output = Path(dr) / "fit"
            resumed = Path(dr) / "resumed"
            ckpt = Path(dr) / "fit.checkpoint.npz"
            writePlink(prefix, geno)
            first = parser.parse_args(
                [
                    "--bfile",
                    str(prefix),
                    "--K",
                    "3",
                    "--iter",
                    "1",
                    "--checkpoint",
                    str(ckpt),
                    "--out",
                    str(output),
                ]
            )
            console = StringIO()
            with redirect_stdout(console):
                app.main(first)
            text = console.getvalue()
            self.assertTrue(
                text.startswith(
                    "------------------------------------------------------\n"
                    f"fastmixture2 v{__version__}\nUnsupervised mode\n"
                    "K=3, seed=42, threads=1, device=CPU\n"
                    "------------------------------------------------------\n"
                )
            )
            self.assertNotIn("J. Meisner", text)
            self.assertIn("Loaded PLINK files.", text)
            self.assertNotIn("\r", text)
            self.assertIn("Data size: 40 samples, 80 SNPs.", text)
            self.assertIn("\nInitialization:\nSVD/ALS initialization.", text)
            self.assertNotIn("SVD range", text)
            self.assertIn("Initial log-likelihood:", text)
            self.assertNotIn("\nMode:", text)
            self.assertNotIn("\nDevice:", text)
            self.assertIn("(1)\tLog-like:", text)
            self.assertIn("Final log-likelihood:", text)
            self.assertIn("\n\nEstimating Q and P using bounded SQP/ZAL on CPU.\n", text)
            self.assertIn("\n\nTotal elapsed time:", text)
            self.assertIn("Saved Q matrix as", text)
            self.assertFalse(any(line.startswith((" ", "\t")) for line in text.splitlines()))
            self.assertNotIn("source:", text)
            self.assertNotIn("storage:", text)
            log_path = Path(f"{output}.K3.s42.log")
            self.assertIn(f"Saved log file as {log_path}", text)
            log_text = log_path.read_text()
            self.assertEqual(log_text.count("ALS iterations:"), 1)
            self.assertRegex(log_text, r"ALS iterations: [1-9][0-9]*\n")
            self.assertNotIn("ALS iterations:", text)
            sections = ("Options:", "Method:", "Data:", "Runtime:", "Results:", "Output:")
            self.assertEqual(
                [log_text.index(section) for section in sections],
                sorted(log_text.index(section) for section in sections),
            )
            self.assertIn("\tDevice: CPU\n", log_text)
            self.assertNotIn("\tProgress:", log_text)
            self.assertIn(f"\tSource: {prefix}.bed\n", log_text)
            self.assertIn("\tStorage: Packed 2-bit\n", log_text)
            self.assertIn("\tOptimizer: Bounded SQP/ZAL", log_text)
            self.assertIn(
                "\tPrecision: Float64 SQP statistics | float64 EM/QN and likelihood checks\n",
                log_text,
            )
            self.assertIn("\tStatus: Iteration limit\n", log_text)
            self.assertNotIn("\tOptimizer status:", log_text)
            self.assertNotIn("\tOptimizer iterations:", log_text)
            self.assertIn("\tFinal log-likelihood: -3", log_text)
            self.assertIn("\tQ values: 40 samples x 3 components = 120\n", log_text)
            self.assertIn("\tP values: 80 variants x 3 components = 240\n", log_text)
            self.assertIn("\tNumeric format: 10 decimal places\n", log_text)
            with np.load(ckpt, allow_pickle=False) as saved:
                self.assertEqual(int(saved["iteration"]), 1)
                val = log_text.split("\tFinal log-likelihood: ", 1)[1].splitlines()[0]
                self.assertEqual(float(val), float(saved["likelihood"]))
                final = text.split("Final log-likelihood: ", 1)[1].splitlines()[0]
                self.assertAlmostEqual(float(final), float(saved["likelihood"]), places=6)

            second = parser.parse_args(
                [
                    "--bfile",
                    str(prefix),
                    "--K",
                    "3",
                    "--iter",
                    "1",
                    "--resume",
                    str(ckpt),
                    "--out",
                    str(resumed),
                ]
            )
            console = StringIO()
            with redirect_stdout(console):
                app.main(second)
            self.assertIn("Resumed checkpoint at iteration 1.", console.getvalue())
            self.assertNotIn("ALS iterations:", Path(f"{resumed}.K3.s42.log").read_text())
            with np.load(ckpt, allow_pickle=False) as saved:
                self.assertEqual(int(saved["iteration"]), 2)

    def test_cli_logs_literal_paths_containing_colons(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            prefix, ref, output = root / "panel:called", root / "reference:freqs.P", root / "fit"
            writePlink(prefix, G[:20, :8])
            np.savetxt(ref, P[:20], fmt="%.17g")
            args = parser.parse_args(
                [
                    "--bfile",
                    str(prefix),
                    "--K",
                    str(K),
                    "--projection",
                    str(ref),
                    "--iter",
                    "1",
                    "--out",
                    str(output),
                ]
            )
            with redirect_stdout(StringIO()):
                app.main(args)
            text = Path(f"{output}.K{K}.s42.log").read_text()
            opts = text.split("\nOptions:\n", 1)[1].split("\nMethod:\n", 1)[0]
            self.assertIn(f"\t--bfile {prefix}\n", opts)
            self.assertIn(f"\t--projection {ref}\n", opts)

    def test_cpu_mode_checkpoints_resume_without_reinitialization(self):
        parser, fit, load = buildParser(), functions.hybridRun, app.loadCheckpoint
        for gl in (False, True):
            with tempfile.TemporaryDirectory() as dr:
                root = Path(dr)
                geno, x, p0, _ = makeLikelihoodFixture(M=24, N=9, K=3)
                geno[2, -1] = 9
                x["data"][2, -1] = np.float32(1 / 3)
                src = root / ("panel.gz" if gl else "panel")
                if gl:
                    writeBeagle(src, x["data"])
                else:
                    writePlink(src, geno)
                pth, yth = root / "reference.P", root / "labels.pop"
                np.savetxt(pth, p0, fmt="%.17g")
                y = np.array([1, 2, 3, 1, 2, 3, 0, 0, 0], np.uint8)
                np.savetxt(yth, y, fmt="%d")
                labels = np.zeros((y.size, 3))
                kernels.superQ(labels, y)
                args = [
                    "--beagle" if gl else "--bfile",
                    str(src),
                    "--K",
                    "3",
                    "--threads",
                    os.environ.get("OMP_NUM_THREADS", "1"),
                    "--iter",
                    "1",
                    "--tole",
                    "0",
                ]
                for mode in ("supervised", "projection"):
                    with self.subTest(likelihood=gl, mode=mode):
                        fixed = mode == "projection"
                        ckpt = root / f"{mode}.npz"
                        option = [f"--{mode}", str(pth if fixed else yth)]
                        saved, results, refs = None, [], []

                        def read(*a):
                            res = load(*a)
                            if fixed and res[0] is not None:
                                refs.append(weakref.ref(res[0]))
                            return res

                        def inspect(data, p, q, nr, lab, run, fixed=False):
                            if saved is not None:
                                if fixed:
                                    self.assertEqual(len(refs), 1)
                                    self.assertIsNone(refs[0]())
                                np.testing.assert_array_equal(p, p0 if fixed else saved[0])
                                np.testing.assert_array_equal(q, saved[1])
                                self.assertEqual(run["off"], 1)
                                self.assertAlmostEqual(run["L0"], saved[2], places=8)
                            before = kernels.loglikeMissing(data, p, q)
                            res = fit(data, p, q, nr, lab, run, fixed=fixed)
                            self.assertGreaterEqual(res["like"], before - 1e-9)
                            np.testing.assert_allclose(
                                res["like"],
                                kernels.loglikeMissing(data, p, q),
                                atol=1e-9,
                                rtol=1e-12,
                            )
                            if fixed:
                                np.testing.assert_array_equal(p, p0)
                            else:
                                np.testing.assert_array_equal(lab, y)
                                np.testing.assert_array_equal(q[y > 0], labels[y > 0])
                            results.append(res)
                            return res

                        first = parser.parse_args(
                            args + option + ["--checkpoint", str(ckpt), "--out", str(root / mode)]
                        )
                        second = parser.parse_args(
                            args
                            + option
                            + ["--resume", str(ckpt), "--out", str(root / f"{mode}-resume")]
                        )
                        with (
                            patch.object(functions, "hybridRun", side_effect=inspect),
                            redirect_stdout(StringIO()),
                        ):
                            app.main(first)
                            with np.load(ckpt, allow_pickle=False) as dat:
                                self.assertEqual(int(dat["iteration"]), 1)
                                self.assertEqual(float(dat["likelihood"]), results[-1]["like"])
                                saved = (
                                    None if fixed else dat["P"].copy(),
                                    dat["Q"].copy(),
                                    float(dat["likelihood"]),
                                )
                                legacy = {name: dat[name] for name in dat.files} if fixed else None
                            if fixed:
                                np.savez(ckpt, **legacy, P=p0)
                            with (
                                patch.object(app, "loadCheckpoint", side_effect=read),
                                patch.object(
                                    kernels, "initP", side_effect=AssertionError("P reinitialized")
                                ),
                                patch.object(
                                    kernels, "initQ", side_effect=AssertionError("Q reinitialized")
                                ),
                                patch.object(
                                    utils,
                                    "initializeUnsupervised",
                                    side_effect=AssertionError("SVD reinitialized"),
                                ),
                            ):
                                app.main(second)
                        self.assertEqual(len(results), 2)
                        with np.load(ckpt, allow_pickle=False) as dat:
                            self.assertEqual(int(dat["iteration"]), 2)
                            self.assertEqual("P" in dat.files, not fixed)
                            self.assertEqual(float(dat["likelihood"]), results[-1]["like"])
                            self.assertGreaterEqual(float(dat["likelihood"]), saved[2] - 1e-9)
                            if not fixed:
                                np.testing.assert_array_equal(dat["Q"][y > 0], labels[y > 0])

    def test_console_timings_and_status_formatting(self):
        console = StringIO()
        with redirect_stdout(console):
            functions.printTiming("Loaded PLINK files.", 1.0)
            functions.printTiming("SVD/ALS initialization.", 2.0)
            functions.printTiming("Exact SQP/ZAL refinement.", 3.0)
            functions.printProgress(1_000, -1_234_567.8, 1_234.5)
        rows = console.getvalue().splitlines()
        cols = [len(row.rsplit("(", 1)[0].expandtabs(8)) for row in rows]
        self.assertEqual(cols, [48, 48, 48, 48])
        self.assertIn("(1000)\tLog-like: -1234567.800000", rows[-1])
        self.assertNotIn("dL:", rows[-1])
        self.assertTrue(rows[-1].endswith("(1234.5s)"))

        status = StringIO()
        with redirect_stdout(status):
            functions.printStatus("converged")
            functions.printStatus("iteration limit")
            functions.printStatus("stalled optimization")
            functions.printStatus("numerical failure")
            functions.printStatus("subset handoff")
        self.assertEqual(
            status.getvalue().splitlines(),
            [
                "Converged.",
                "Iteration limit reached.",
                "Optimization stalled. Returning the best accepted estimate.",
                "Numerical failure. Returning the best accepted estimate.",
                "Continuing with all markers.",
            ],
        )

    def test_progress_and_summaries_match_across_inputs_and_backends(self):
        def candidate(_G, p0, q0, p1, _p2, q1, _q2, *_args):
            p1[:] = p0
            q1[:] = q0
            candidate.L += 1.0
            return candidate.L, True

        def proposal(_cp, _D, *args):
            return candidate(None, *args)

        def finish(_D, _P, _Q, _p, _q, L, n, conv, status, ts, _save, _last, _fixed, run):
            return functions.finishRun(run, L, n, conv, status, gpu.perf_counter() - ts)

        report = functions.printProgress

        def record(*args):
            calls.append(args)
            report(*args)

        expected = {}
        for cuda in (False, True):
            for gl in (False, True):
                X = packGenotypes(G)
                if gl:
                    L = np.full((M, N, 3), 0.1, np.float32)
                    L[..., 0] = 0.8
                    X = kernels.likelihoodData(L)
                for check, count, steps in (
                    (1, 3, [1, 2, 3]),
                    (2, 3, [1, 2]),
                    (5, 10, [1, 5, 10]),
                    (2, 3, []),
                ):
                    quiet = not steps
                    p, q = P.copy(), Q.copy()
                    calls, lines, out = [], [], StringIO()
                    candidate.L = 0.0
                    ticks = (0.0, 1.0, 3.0, 6.0, 10.0)
                    D = dict(
                        cp=np,
                        np=np,
                        P=p,
                        Q=q,
                        p1=p.copy(),
                        p2=p.copy(),
                        q1=q.copy(),
                        q2=q.copy(),
                        Z=functions.zalState(p, q),
                        mode="resident",
                        mixed=False,
                    )
                    run = dict(iter=count, tole=0.0, check=check, quiet=quiet, log=lines.append)
                    with (
                        self.subTest(cuda=cuda, gl=gl, check=check, quiet=quiet),
                        patch.object(functions, "_sqpCandidate", side_effect=candidate),
                        patch.object(functions, "_likelihoodSqpCandidate", side_effect=candidate),
                        patch.object(functions, "time", side_effect=ticks),
                        patch.object(functions, "printProgress", side_effect=record),
                        patch.object(gpu, "printProgress", side_effect=record),
                        patch.object(gpu, "_selectBackend", return_value=D),
                        patch.object(gpu, "_superQ"),
                        patch.object(gpu, "_cudaInfo"),
                        patch.object(gpu, "_releaseMixed"),
                        patch.object(gpu, "_sqpProposal", side_effect=proposal),
                        patch.object(gpu, "_finishCuda", side_effect=finish),
                        patch.object(
                            gpu, "perf_counter", side_effect=(0.0, *ticks) if gl else ticks
                        ),
                        redirect_stdout(out),
                    ):
                        nrm = np.full(N, 2.0 * M)
                        if cuda:
                            fn = gpu._likelihoodRun if gl else gpu._sqpRun
                            fn(np, np, X, p, q, nrm, None, run, 0.0, False)
                        else:
                            fn = functions.likelihoodRun if gl else functions.sqpRun
                            fn(X, p, q, nrm, None, run, L0=0.0)
                    self.assertEqual([x[0] for x in calls], steps)
                    self.assertEqual([x[2] for x in calls], [1.0, 2.0, 3.0][: len(steps)])
                    text = out.getvalue().replace("CUDA", "CPU")
                    key = check, quiet
                    if key not in expected:
                        expected[key] = text, lines
                    self.assertEqual((text, lines), expected[key])

    def test_sqp_checkpoint_callback_receives_restored_best_estimate(self):
        p = P.copy()
        q = Q.copy()
        q_nrm = np.full(N, 2.0 * M)
        saved = []

        def saveAccepted(p_cur, q_cur, L, it):
            saved.append((p_cur.copy(), q_cur.copy(), L, it))

        res = functions.sqpRun(
            packGenotypes(G),
            p,
            q,
            q_nrm,
            None,
            {"iter": 2, "tole": 0.0, "check": 10, "save": saveAccepted, "off": 7},
        )
        self.assertEqual(saved[-1][3], res["iter"])
        self.assertEqual(res["iter"], 9)
        np.testing.assert_almost_equal(saved[-1][2], res["like"], decimal=10)
        np.testing.assert_array_equal(saved[-1][0], p)
        np.testing.assert_array_equal(saved[-1][1], q)

    def test_cli_defaults_and_option_validation(self):
        parser = buildParser()
        args = parser.parse_args(["--bfile", "panel", "--K", "5"])
        self.assertFalse(hasattr(args, "genotype_storage"))
        self.assertFalse(args.gpu)
        self.assertFalse(args.exact_cv)
        self.assertFalse(args.random_init)
        random_args = parser.parse_args(["--bfile", "panel", "--K", "5", "--random-init"])
        self.assertTrue(random_args.random_init)
        self.assertIn(
            "Initialization: random Q/P", app.methodInfo(random_args, False, "unsupervised")
        )
        self.assertTrue(parser.parse_args(["--bfile", "panel", "--K", "5", "--gpu"]).gpu)
        self.assertTrue(
            parser.parse_args(["--bfile", "panel", "--K", "5", "--cv", "5", "--exact-cv"]).exact_cv
        )
        for inp in ("--bfile", "--beagle"):
            for device in ([], ["--gpu"]):
                base = [inp, "panel", "--K", "3", *device]
                self.assertEqual(parser.parse_args(base).tole, 1e-10)
                for value in ("0", "1e-7", "1e-12"):
                    self.assertEqual(parser.parse_args([*base, "--tole", value]).tole, float(value))

        for mode in ("--supervised", "--projection"):
            bad = parser.parse_args(["--bfile", "panel", "--K", "3", "--random-init", mode, "ref"])
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "unsupervised mode"):
                app._validateArgs(bad)

        amb = parser.parse_args(["--bfile", "panel", "--K", "5", "--allow-ambiguous"])
        with self.assertRaisesRegex(ValueError, "requires --projection"):
            app._validateArgs(amb)

        self.assertNotIn("--genotype-storage", parser.format_help())
        for storage in ("auto", "decoded", "packed"):
            with self.subTest(storage=storage), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as err:
                    parser.parse_args(
                        ["--bfile", "panel", "--K", "3", "--genotype-storage", storage]
                    )
                self.assertEqual(err.exception.code, 2)

    def test_batch_reuses_input_and_matches_independent_fits(self):
        parser = buildParser()
        x, G0, _, _ = makeLikelihoodFixture(M=24, N=9, K=3)
        for gl in (False, True):
            with self.subTest(gl=gl), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                if gl:
                    src = root / "panel.gz"
                    writeBeagle(src, G0["data"])
                    opts = ["--beagle", str(src)]
                    reader = "readBeagle"
                else:
                    src = [root / "chr1", root / "chr2"]
                    for p, g in zip(src, (x[:11], x[11:]), strict=True):
                        writePlink(p, g)
                    opts = ["--bfile", *map(str, src)]
                    reader = "readPlink"
                opts += ["--random-init", "--iter", "2", "--write-info", "--restarts", "1"]

                def fit(name, flags):
                    args = parser.parse_args(opts + flags.split() + ["--out", str(root / name)])
                    console = StringIO()
                    with threadLimit(1), redirect_stdout(console):
                        app.main(args)
                    return console.getvalue()

                with patch.object(utils, reader, wraps=getattr(utils, reader)) as read:
                    text = fit("batch", "--K 1 2 3 2 --seed 42 43")
                    self.assertEqual(read.call_count, 1)
                self.assertNotIn("\r", text)
                self.assertEqual(text.count("Reused input data."), 5)
                self.assertEqual(text.count("Trying 1 restart round."), 4)
                i = 0
                for k in (1, 2, 3):
                    for seed in (42, 43):
                        i += 1
                        self.assertIn(f"Fit {i}/6 | Unsupervised mode\nK={k}, seed={seed},", text)
                        fit("single", f"--K {k} --seed {seed}")
                        stem = f"K{k}.s{seed}"
                        log = (root / f"batch.{stem}.log").read_text()
                        self.assertIn(f"\nFit: {i}/6\n", log)
                        self.assertIn(f"\t--K {k}\n", log)
                        self.assertIn(f"\t--seed {seed}\n", log)
                        self.assertEqual(log.count("Restart results:"), int(k > 1))
                        self.assertEqual(log.count("Restart selection:"), int(k > 1))
                        for ext in ("P", "Q"):
                            self.assertEqual(
                                (root / f"batch.{stem}.{ext}").read_bytes(),
                                (root / f"single.{stem}.{ext}").read_bytes(),
                            )
                self.assertEqual(len(list(root.glob("batch.*.log"))), 6)

    def test_batch_validates_options_before_writing_fits(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "panel"
            writePlink(src, G[:24, :8])
            opts = ["--bfile", str(src), "--out", str(root / "batch"), "--K", "2", "3"]
            for flags, msg in (
                (["--seed", "42", "-1"], "Please select a seed"),
                (["--exact-cv"], "--exact-cv requires --cv"),
                (["--checkpoint", str(root)], "Batch checkpoint path is a directory"),
                (["--checkpoint", str(root / "batch.K2.s42.Q")], "aliases"),
                (["--projection", str(src.with_suffix(".bim"))], "Projection requires a single K"),
            ):
                with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, msg):
                    app.main(parser.parse_args(opts + flags))
            self.assertFalse(list(root.glob("batch.*")))

    def test_batch_reuses_likelihood_frequencies_and_seeded_initialization(self):
        parser = buildParser()
        _, G_gl, _, _ = makeLikelihoodFixture(M=64, N=32)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "panel.gz"
            writeBeagle(src, G_gl["data"])
            opts = ["--beagle", str(src), "--save-gl-cache", "--iter", "2"]
            sample = utils._sampleData

            def gather(G, s, idx, rest, limit, run=None):
                return sample(G, s, idx, rest, min(2048, limit), run=run)

            def fit(name, *args):
                console = StringIO()
                with redirect_stdout(console):
                    app.main(parser.parse_args(opts + ["--out", str(root / name), *args]))
                return console.getvalue()

            with (
                patch.object(defaults, "INITIALIZATION_MARKERS", 40),
                patch.object(defaults, "INITIALIZATION_SAMPLES", 20),
                patch.object(utils, "_sampleData", side_effect=gather) as split,
                patch.object(utils, "_svdSketch", wraps=utils._svdSketch) as svd_sketch,
                patch.object(
                    kernels._shared,
                    "estimateLikelihoodFreq",
                    wraps=kernels._shared.estimateLikelihoodFreq,
                ) as freq,
            ):
                text = fit("batch", "--K", "2", "3", "--seed", "42", "43")
                self.assertEqual(svd_sketch.call_count, 2)
                self.assertEqual(split.call_count, 2)
                self.assertEqual(freq.call_count, 1)
                i = 0
                for k in (2, 3):
                    for seed in (42, 43):
                        i += 1
                        self.assertIn(f"Fit {i}/4 | Unsupervised mode\nK={k}, seed={seed},", text)
                        stem = f"K{k}.s{seed}"
                        fit(stem, "--K", str(k), "--seed", str(seed))
                        for ext in ("P", "Q"):
                            np.testing.assert_allclose(
                                np.loadtxt(root / f"batch.{stem}.{ext}"),
                                np.loadtxt(root / f"{stem}.{stem}.{ext}"),
                                atol=1e-10,
                                rtol=0,
                            )

            wide = root / "wide"
            G_wide, _, _, _ = makeEmFixture("packed", 48, 36, 3)
            writePlink(wide, _unpack(G_wide))
            wide_args = parser.parse_args(
                [
                    "--bfile",
                    str(wide),
                    "--K",
                    "2",
                    "14",
                    "--seed",
                    "42",
                    "--iter",
                    "1",
                    "--out",
                    str(root / "wide_batch"),
                ]
            )
            with (
                patch.object(utils, "_svdSketch", wraps=utils._svdSketch) as sketch,
                redirect_stdout(StringIO()),
            ):
                app.main(wide_args)
            self.assertEqual(sketch.call_count, 1)

    def test_batch_reuses_projection_and_supervision_inputs(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "panel"
            writePlink(src, G)
            pth = root / "p.txt"
            pth.write_text(
                "SNP A1 A2 A B C\n" + "".join(f"rs{i} C A 0.2 0.5 0.7\n" for i in range(M))
            )
            ref = root / "y.txt"
            ref.write_text("FID IID POP\n" + "".join(f"F{i} I{i} {i % 4}\n" for i in range(N)))
            opts = ["--bfile", str(src), "--K", str(K), "--iter", "2"]
            for mode, path in (("projection", pth), ("supervised", ref)):

                def fit(name, *seeds):
                    args = opts + [f"--{mode}", str(path), "--seed", *seeds]
                    with threadLimit(1), redirect_stdout(StringIO()):
                        app.main(parser.parse_args(args + ["--out", str(root / name)]))

                with (
                    self.subTest(mode=mode),
                    patch.object(utils, "_readProjection", wraps=utils._readProjection) as p,
                    patch.object(utils, "readSupervision", wraps=utils.readSupervision) as y,
                    patch.object(kernels, "initP", wraps=kernels.initP) as init,
                ):
                    fit("batch", "42", "43")
                    self.assertEqual(p.call_count, int(mode == "projection"))
                    self.assertEqual(y.call_count, int(mode == "supervised"))
                    self.assertEqual(init.call_count, int(mode == "supervised"))
                    for seed in ("42", "43"):
                        fit("single", seed)
                        for ext in ("Q",) if mode == "projection" else ("P", "Q"):
                            stem = f"K{K}.s{seed}.{ext}"
                            self.assertEqual(
                                (root / f"batch.{stem}").read_bytes(),
                                (root / f"single.{stem}").read_bytes(),
                            )

    def test_random_initialization_preserves_checkpoint_starts(self):
        parser, fit = buildParser(), functions.hybridRun
        for gl in (False, True):
            with self.subTest(gl=gl), tempfile.TemporaryDirectory() as dr:
                root = Path(dr)
                x, data, _, _ = makeLikelihoodFixture(M=24, N=9, K=3)
                src = root / ("panel.gz" if gl else "panel")
                if gl:
                    writeBeagle(src, data["data"])
                else:
                    writePlink(src, x)
                ckpt = root / "fit.npz"
                args = [
                    "--beagle" if gl else "--bfile",
                    str(src),
                    "--K",
                    "3",
                    "--threads",
                    os.environ.get("OMP_NUM_THREADS", "1"),
                    "--iter",
                    "1",
                    "--random-init",
                    "--out",
                    str(root / "fit"),
                ]
                with redirect_stdout(StringIO()):
                    app.main(parser.parse_args(args + ["--checkpoint", str(ckpt)]))
                with np.load(ckpt, allow_pickle=False) as dat:
                    p0, q0 = dat["P"].copy(), dat["Q"].copy()

                def inspect(data, p, q, nr, y, run, fixed=False):
                    np.testing.assert_array_equal(p, p0)
                    np.testing.assert_array_equal(q, q0)
                    self.assertEqual(run["off"], 1)
                    return fit(data, p, q, nr, y, run, fixed=fixed)

                with (
                    patch.object(
                        utils, "initializeRandom", side_effect=AssertionError("Restarted")
                    ),
                    patch.object(functions, "hybridRun", side_effect=inspect),
                    redirect_stdout(StringIO()),
                ):
                    app.main(parser.parse_args(args + ["--resume", str(ckpt)]))
                log = Path(f"{root / 'fit'}.K3.s42.log").read_text()
                self.assertIn("Initialization: Checkpoint", log)
                self.assertNotIn("Random initialization:", log)

    def test_supervised_and_projection_cli_modes(self):
        geno = G[:80, :40]
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            prefix = root / "tiny"
            bim = "1 rs0 0 1 A T\n" + "".join(f"1 rs{j} 0 {j + 1} A C\n" for j in range(1, 80))
            writePlink(prefix, geno, bim=bim)

            labels = np.resize(np.arange(1, 4), 40)
            yth = root / "labels.txt"
            yth.write_text(
                "FID IID POP\n" + "".join(f"F{i} I{i} {label}\n" for i, label in enumerate(labels))
            )
            supervised = root / "supervised"
            args = parser.parse_args(
                [
                    "--bfile",
                    str(prefix),
                    "--K",
                    "3",
                    "--supervised",
                    str(yth),
                    "--iter",
                    "2",
                    "--write-info",
                    "--out",
                    str(supervised),
                ]
            )
            console = StringIO()
            with redirect_stdout(console):
                app.main(args)
            self.assertIn(f"fastmixture2 v{__version__}\nSupervised mode\n", console.getvalue())
            q_path = Path(f"{supervised}.K3.s42.Q")
            p_path = Path(f"{supervised}.K3.s42.P")
            self.assertEqual(q_path.read_text().splitlines()[0], "FID\tIID\tPOP1\tPOP2\tPOP3")
            self.assertEqual(p_path.read_text().splitlines()[0], "SNP\tA1\tA2\tPOP1\tPOP2\tPOP3")
            q = np.loadtxt(q_path, skiprows=1, usecols=range(2, 5))
            np.testing.assert_array_equal(np.argmax(q, axis=1), labels - 1)
            self.assertTrue(np.all(q >= 0.0))
            np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=2e-6)
            self.assertTrue(p_path.is_file())
            log = Path(f"{supervised}.K3.s42.log").read_text()
            self.assertIn("\tQ values: 40 samples x 3 components = 120\n", log)
            self.assertIn("\tP values: 80 variants x 3 components = 240\n", log)
            self.assertIn("\tIdentifiers: FID/IID in Q and SNP/A1/A2 in P\n", log)

            lines = p_path.read_text().splitlines()
            lines[0] = "SNP\tA1\tA2\tAFR\tEUR\tEAS"
            p_path.write_text("\n".join(lines) + "\n")
            pth = p_path
            projection = root / "projection"
            args = parser.parse_args(
                [
                    "--bfile",
                    str(prefix),
                    "--K",
                    "3",
                    "--projection",
                    str(pth),
                    "--iter",
                    "2",
                    "--write-info",
                    "--out",
                    str(projection),
                ]
            )
            console = StringIO()
            with (
                redirect_stdout(console),
                self.assertRaisesRegex(ValueError, "Strand-ambiguous projection variant rs0"),
            ):
                app.main(args)
            args.allow_ambiguous = True
            console = StringIO()
            with redirect_stdout(console):
                app.main(args)
            text = console.getvalue()
            self.assertIn(f"fastmixture2 v{__version__}\nProjection mode\n", text)
            self.assertIn(
                "\nVariant metadata: variants validated (0 flipped, 1 strand-ambiguous trusted).\n",
                text,
            )
            q_path = Path(f"{projection}.K3.s42.Q")
            self.assertEqual(q_path.read_text().splitlines()[0], "FID\tIID\tAFR\tEUR\tEAS")
            q = np.loadtxt(q_path, skiprows=1, usecols=range(2, 5))
            self.assertTrue(np.all(np.isfinite(q)))
            self.assertTrue(np.all(q >= 0.0))
            np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=2e-6)
            self.assertFalse(Path(f"{projection}.K3.s42.P").exists())
            log = Path(f"{projection}.K3.s42.log").read_text()
            self.assertIn("\t--allow-ambiguous\n", log)
            self.assertIn("variants validated (0 flipped, 1 strand-ambiguous trusted)", log)
            self.assertIn("\tQ values: 40 samples x 3 components = 120\n", log)
            self.assertNotIn("\tP values:", log)
            self.assertNotIn("\tP matrix:", log)

    def test_resumable_batch_skips_completed_resumes_active_and_validates(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            src = root / "panel"
            writePlink(src, G[:48, :16])
            ref_out = root / "ref"
            base = [
                "--bfile",
                str(src),
                "--K",
                "2",
                "3",
                "4",
                "--seed",
                "42",
                "43",
                "--iter",
                "3",
                "--tole",
                "0",
            ]
            with redirect_stdout(StringIO()):
                app.main(parser.parse_args(base + ["--out", str(ref_out)]))

            # Interrupt mid-batch during fit #2 (K=2, seed=43) after its first checkpoint lands
            out = root / "batch"
            ckpt = root / "batch.ckpt"
            fit_ckpt = Path(f"{ckpt}.fit.npz")
            orig_save = app.saveCheckpoint
            calls = {"k2_43": 0}

            def interruptSecond(pth, P, Q, L, it, mode, seed, source=""):
                orig_save(pth, P, Q, L, it, mode, seed, source)
                if seed == 43 and Q.shape[1] == 2:
                    calls["k2_43"] += 1
                    if calls["k2_43"] == 2:
                        raise RuntimeError("simulated preemption")

            with (
                patch.object(defaults, "CHECKPOINT_INTERVAL", 1),
                patch.object(app, "saveCheckpoint", side_effect=interruptSecond),
                redirect_stdout(StringIO()),
                self.assertRaisesRegex(RuntimeError, "simulated preemption"),
            ):
                app.main(parser.parse_args(base + ["--out", str(out), "--checkpoint", str(ckpt)]))

            dat = json.loads(ckpt.read_text(encoding="utf-8"))
            self.assertEqual(dat["fits"], [[2, 42], [2, 43], [3, 42], [3, 43], [4, 42], [4, 43]])
            self.assertEqual(list(dat["completed"]), ["2:42"])
            self.assertEqual(dat["active"], {"K": 2, "seed": 43})
            self.assertTrue(fit_ckpt.is_file())

            # Resume into a new manifest path while keeping the old manifest intact
            ckpt2 = root / "batch2.ckpt"
            console = StringIO()
            with (
                patch.object(utils, "_svdSketch", wraps=utils._svdSketch) as svd,
                redirect_stdout(console),
            ):
                app.main(
                    parser.parse_args(
                        base
                        + ["--out", str(out), "--resume", str(ckpt), "--checkpoint", str(ckpt2)]
                    )
                )
            text = console.getvalue()
            self.assertNotIn("Fit 1/6", text)
            self.assertIn("Fit 2/6 | Unsupervised mode\nK=2, seed=43,", text)
            self.assertIn("Resumed checkpoint at iteration 1.", text)
            for i, (k, s) in enumerate(((3, 42), (3, 43), (4, 42), (4, 43)), 3):
                self.assertIn(f"Fit {i}/6 | Unsupervised mode\nK={k}, seed={s},", text)
            # Resumed K=2 s=43 skips SVD; seeds 42 and 43 each share one sketch across K=3,4
            self.assertEqual(svd.call_count, 2)
            self.assertFalse(Path(f"{ckpt2}.fit.npz").exists())
            self.assertTrue(fit_ckpt.is_file())
            dat2 = json.loads(ckpt2.read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(dat2["completed"]), ["2:42", "2:43", "3:42", "3:43", "4:42", "4:43"]
            )
            self.assertIsNone(dat2["active"])
            self.assertIn("Initialization: Checkpoint", Path(f"{out}.K2.s43.log").read_text())
            self.assertNotIn("Initialization: Checkpoint", Path(f"{out}.K3.s42.log").read_text())
            for k, s in ((2, 42), (3, 42), (3, 43), (4, 42), (4, 43)):
                for ext in ("P", "Q"):
                    self.assertEqual(
                        Path(f"{out}.K{k}.s{s}.{ext}").read_bytes(),
                        Path(f"{ref_out}.K{k}.s{s}.{ext}").read_bytes(),
                    )

            # Re-resuming a fully completed batch returns cleanly without reading genotype data
            done_out = StringIO()
            with (
                patch.object(utils, "readPlink", side_effect=AssertionError("Unexpected read")),
                redirect_stdout(done_out),
            ):
                app.main(parser.parse_args(base + ["--out", str(out), "--resume", str(ckpt2)]))
            self.assertIn("All 6 batch fits are already complete.", done_out.getvalue())

            # Validation rejects mismatched fits, options, single-fit npz, and tampered outputs
            for ks, seeds in ((("2", "3", "5"), ("42", "43")), (("2", "3", "4"), ("43", "42"))):
                with self.assertRaisesRegex(ValueError, "fits do not match"):
                    app.main(
                        parser.parse_args(
                            [
                                "--bfile",
                                str(src),
                                "--K",
                                *ks,
                                "--seed",
                                *seeds,
                                "--iter",
                                "3",
                                "--tole",
                                "0",
                                "--out",
                                str(out),
                                "--resume",
                                str(ckpt2),
                            ]
                        )
                    )
            with self.assertRaisesRegex(ValueError, "options do not match"):
                app.main(
                    parser.parse_args(
                        base + ["--no-freqs", "--out", str(out), "--resume", str(ckpt2)]
                    )
                )
            with self.assertRaisesRegex(ValueError, "Invalid batch checkpoint manifest"):
                app.main(parser.parse_args(base + ["--out", str(out), "--resume", str(fit_ckpt)]))
            Path(f"{out}.K2.s42.Q").write_text("corrupted\n")
            with self.assertRaisesRegex(ValueError, "does not match manifest"):
                app.main(parser.parse_args(base + ["--out", str(out), "--resume", str(ckpt2)]))
            Path(f"{out}.K2.s42.Q").unlink()
            with self.assertRaisesRegex(ValueError, "output is missing"):
                app.main(parser.parse_args(base + ["--out", str(out), "--resume", str(ckpt2)]))

    def test_batch_k_first_order_and_cache_bounds(self):
        parser = buildParser()
        G_fix, _, _, _ = makeEmFixture("packed", 64, 32, 4)
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            src = root / "panel"
            writePlink(src, _unpack(G_fix))
            opts = ["--bfile", str(src), "--iter", "2"]

            def fit(name, *args):
                console = StringIO()
                with threadLimit(1), redirect_stdout(console):
                    app.main(parser.parse_args(opts + ["--out", str(root / name), *args]))
                return console.getvalue()

            with (
                patch.object(defaults, "INITIALIZATION_MARKERS", 40),
                patch.object(utils, "_svdSketch", wraps=utils._svdSketch) as sketch,
                patch.object(utils, "_subsetData", wraps=utils._subsetData) as subset,
            ):
                text = fit("batch", "--K", "2", "3", "4", "--seed", "1", "2", "3")
                self.assertEqual(sketch.call_count, 3)
                self.assertEqual(subset.call_count, 3)

            expected = [(k, s) for k in (2, 3, 4) for s in (1, 2, 3)]
            pos = -1
            for i, (k, s) in enumerate(expected, 1):
                header = f"Fit {i}/9 | Unsupervised mode\nK={k}, seed={s},"
                nxt = text.find(header)
                self.assertGreater(nxt, pos)
                pos = nxt
                stem = f"K{k}.s{s}"
                with patch.object(defaults, "INITIALIZATION_MARKERS", 40):
                    fit("single", "--K", str(k), "--seed", str(s))
                for ext in ("P", "Q"):
                    self.assertEqual(
                        (root / f"batch.{stem}.{ext}").read_bytes(),
                        (root / f"single.{stem}.{ext}").read_bytes(),
                    )

            # Tight shared RAM cap caches one seed across K without exceeding the budget
            sketch_bytes = 4 * (40 + 32) * defaults.svdWidth(40, 32, 3)
            cap = sketch_bytes + sketch_bytes // 2
            with (
                patch.object(defaults, "INITIALIZATION_MARKERS", 40),
                patch.object(defaults, "BATCH_CACHE_BYTES", cap),
                patch.object(plink, "availableHostRamBytes", return_value=16 * cap),
                patch.object(utils, "_svdSketch", wraps=utils._svdSketch) as sketch,
            ):
                fit("capped", "--K", "2", "3", "4", "--seed", "1", "2", "3")
                self.assertEqual(sketch.call_count, 7)
            for k, s in ((2, 1), (4, 1), (4, 3)):
                stem = f"K{k}.s{s}"
                for ext in ("P", "Q"):
                    self.assertEqual(
                        (root / f"capped.{stem}.{ext}").read_bytes(),
                        (root / f"batch.{stem}.{ext}").read_bytes(),
                    )

            # Tight scratch disk avoids pinning mapped panels across multiple active seeds
            sub_fn = utils._subsetData
            panel_bytes = 40 * ((32 + 3) // 4)
            tight_free = panel_bytes + (64 << 20) + max(1, panel_bytes // 16)

            def mappedSubset(G_in, s, limit, order=None, run=None):
                return sub_fn(G_in, s, min(64, limit), order=order, run=run)

            with (
                patch.object(defaults, "INITIALIZATION_MARKERS", 40),
                patch.object(utils, "_subsetData", side_effect=mappedSubset) as subset,
                patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=tight_free)),
            ):
                fit("tight", "--K", "2", "3", "4", "--seed", "1", "2", "3")
                self.assertEqual(subset.call_count, 9)

    def test_prelock_batch_resume_seed_and_svd_cache_guards(self):
        parser = buildParser()
        G_fix, _, _, _ = makeEmFixture("packed", 48, 36, 4)
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            src = root / "panel"
            writePlink(src, _unpack(G_fix))

            # Seed validation rejects bool/float and casts numpy integers cleanly for JSON manifests
            base_args = parser.parse_args(["--bfile", str(src), "--K", "2", "--iter", "1"])
            for bad_seed in (True, 1.5):
                bad = SimpleNamespace(**(vars(base_args) | {"seed": bad_seed}))
                with self.assertRaisesRegex(ValueError, "Please select a seed"):
                    app._validateArgs(bad)
            np_ckpt = root / "np.ckpt"
            np_args = SimpleNamespace(
                **(
                    vars(base_args)
                    | {
                        "K": [np.int64(2), np.int64(3)],
                        "seed": [np.int64(7)],
                        "out": str(root / "np_fit"),
                        "checkpoint": str(np_ckpt),
                    }
                )
            )
            with threadLimit(1), redirect_stdout(StringIO()):
                app.main(np_args)
            self.assertEqual(json.loads(np_ckpt.read_text())["fits"], [[2, 7], [3, 7]])

            # Out-of-order active fit in a batch manifest is rejected
            bad_manifest = root / "bad.ckpt"
            out_m = root / "order"
            m_args = parser.parse_args(
                [
                    "--bfile",
                    str(src),
                    "--K",
                    "2",
                    "1",
                    "--seed",
                    "1",
                    "2",
                    "--iter",
                    "1",
                    "--out",
                    str(out_m),
                    "--checkpoint",
                    str(bad_manifest),
                ]
            )
            with threadLimit(1), redirect_stdout(StringIO()):
                app.main(m_args)
            dat = json.loads(bad_manifest.read_text(encoding="utf-8"))
            dat["completed"] = {}
            dat["active"] = {"K": 2, "seed": 2}
            bad_manifest.write_text(json.dumps(dat), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid batch checkpoint manifest"):
                app.main(
                    parser.parse_args(
                        [
                            "--bfile",
                            str(src),
                            "--K",
                            "2",
                            "1",
                            "--seed",
                            "1",
                            "2",
                            "--iter",
                            "1",
                            "--out",
                            str(out_m),
                            "--resume",
                            str(bad_manifest),
                        ]
                    )
                )

            # Resuming a batch with only K=1 fits pending does not reserve subset scratch
            k1_ckpt = root / "k1.ckpt"
            k1_out = root / "k1"
            k1_args = [
                "--bfile",
                str(src),
                "--K",
                "2",
                "1",
                "--seed",
                "1",
                "--iter",
                "1",
                "--out",
                str(k1_out),
            ]
            with threadLimit(1), redirect_stdout(StringIO()):
                app.main(parser.parse_args(k1_args + ["--checkpoint", str(k1_ckpt)]))
            dat_k1 = json.loads(k1_ckpt.read_text(encoding="utf-8"))
            dat_k1["completed"].pop("1:1")
            k1_ckpt.write_text(json.dumps(dat_k1), encoding="utf-8")
            seen_reserve = []
            orig_read = utils.readPlink

            def spyRead(bfile, run=None):
                seen_reserve.append(bool(run and run.get("reserve_subset")))
                return orig_read(bfile, run=run)

            with (
                patch.object(utils, "readPlink", side_effect=spyRead),
                threadLimit(1),
                redirect_stdout(StringIO()),
            ):
                app.main(parser.parse_args(k1_args + ["--resume", str(k1_ckpt)]))
            self.assertEqual(seen_reserve, [False])

            # Uncacheable svd_rank does not inflate smaller-K SVD widths and still caches width L
            widths = []
            orig_sketch = utils._svdSketch

            def spySketch(G_in, f, M, N, L, chunk, power, rng, s):
                widths.append(L)
                return orig_sketch(G_in, f, M, N, L, chunk, power, rng, s)

            l_small = defaults.svdWidth(48, 36, 1)
            l_large = defaults.svdWidth(48, 36, 13)
            self.assertGreater(l_large, l_small)
            cap = 4 * (48 + 36) * l_small
            with (
                patch.object(defaults, "BATCH_CACHE_BYTES", cap),
                patch.object(utils, "_svdSketch", side_effect=spySketch),
                threadLimit(1),
                redirect_stdout(StringIO()),
            ):
                app.main(
                    parser.parse_args(
                        [
                            "--bfile",
                            str(src),
                            "--K",
                            "2",
                            "3",
                            "14",
                            "--seed",
                            "5",
                            "--iter",
                            "1",
                            "--out",
                            str(root / "svd_cap"),
                        ]
                    )
                )
            self.assertEqual(widths, [l_small, l_large])

            # Empty-sample subset panel returns early without caching in init_cache
            g_empty = _unpack(G_fix).copy()
            g_empty[:20, 0] = 9
            G_empty = packGenotypes(g_empty)
            cache = {"keep_panel": True}
            p_sub = np.full((20, 2), 0.5)
            q_sub = np.full((36, 2), 0.5)
            utils._refineSubset(
                G_empty,
                p_sub,
                q_sub,
                np.arange(20, dtype=np.uint32),
                {"init_cache": cache, "iter": 1},
                lambda *a, **kw: self.fail("Unexpected fit"),
            )
            self.assertNotIn("panel", cache)


### Check wheel validation with repaired OpenMP runtime libraries
class DistributionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fastmixture2-1.2.3-cp314-cp314-linux_x86_64.whl"
        info = "fastmixture2-1.2.3.dist-info"
        self.files = dict.fromkeys(_PKG_FILES, "")
        self.files.update({f"fastmixture2/{name}.so": "" for name in _EXTENSIONS})
        self.files["fastmixture2/__init__.py"] = '__version__ = "1.2.3"\n'
        deps = "".join(f"Requires-Dist: {dep}\n" for dep in _expectedRequires())
        self.files[f"{info}/METADATA"] = (
            "Metadata-Version: 2.4\nName: fastmixture2\nVersion: 1.2.3\n"
            "License-Expression: GPL-3.0-only\n"
            "Project-URL: Source, https://github.com/MeisnerLab/fastmixture2\n"
            f"{deps}"
        )
        self.files[f"{info}/entry_points.txt"] = (
            "[console_scripts]\nfastmixture2 = fastmixture2.main:main\n"
        )
        self.files[f"{info}/licenses/LICENSE"] = "GPL-3.0\n"

    def checkWheel(self, extra=(), bundled=False):
        with zipfile.ZipFile(self.path, "w") as archive:
            for name, data in self.files.items():
                archive.writestr(name, data)
            for name in extra:
                archive.writestr(name, "")
        _validateWheel(self.path, bundled=bundled)

    def test_unrepaired_and_repaired_wheels_are_valid(self):
        for name, extra in (
            (self.path.name, ()),
            (
                self.path.name,
                (
                    "fastmixture2.libs/libgomp-7d204283.so.1.0.0",
                    "fastmixture2.libs/libquadmath-8c3e1296.so.0",
                    "fastmixture2.libs/libgcc_s-134fc219.so",
                ),
            ),
            (
                "fastmixture2-1.2.3-cp314-cp314-macosx_15_0_arm64.whl",
                ("fastmixture2/.dylibs/libomp.dylib",),
            ),
        ):
            with self.subTest(wheel=name, repaired=bool(extra)):
                self.path = self.path.with_name(name)
                self.checkWheel(extra, bundled=bool(extra))

    def test_invalid_wheel_contents_and_paths_are_rejected(self):
        # Bundled validation requires libgomp or libomp, not unrelated runtime libraries
        with self.assertRaisesRegex(ValueError, "Missing bundled OpenMP"):
            self.checkWheel((), bundled=True)
        with self.assertRaisesRegex(ValueError, "Missing bundled OpenMP"):
            self.checkWheel(("fastmixture2.libs/libgcc_s-134fc219.so",), bundled=True)

        # Missing license or mismatched dependencies fail cleanly with ValueError
        info = "fastmixture2-1.2.3.dist-info"
        saved_lic = self.files.pop(f"{info}/licenses/LICENSE")
        with self.assertRaisesRegex(ValueError, "Missing wheel metadata files"):
            self.checkWheel()
        self.files[f"{info}/licenses/LICENSE"] = saved_lic

        saved_meta = self.files[f"{info}/METADATA"]
        self.files[f"{info}/METADATA"] = saved_meta.replace("numpy>=2.0", "numpy>=1.0")
        with self.assertRaisesRegex(ValueError, "dependencies do not match"):
            self.checkWheel()
        self.files[f"{info}/METADATA"] = saved_meta
        for name in (
            "fastmixture2/experimental.py",
            "fastmixture2/.dylibs/helper.py",
            "fastmixture2/.dylibs/nested/libomp.dylib",
            "fastmixture2.libs/helper.py",
            "fastmixture2.libs/nested/libgomp.so.1",
            "another.libs/libgomp.so.1",
            "benchmarks/result.txt",
        ):
            with self.subTest(unrelated=name), self.assertRaises(ValueError):
                self.checkWheel((name,))
        for name in (
            "/fastmixture2.libs/libgomp.so.1",
            "fastmixture2.libs/../libgomp.so.1",
            "fastmixture2/.dylibs/../libomp.dylib",
            "fastmixture2-1.2.3.dist-info/../../outside",
            "fastmixture2-1.2.3.dist-info/./METADATA.copy",
            "fastmixture2-1.2.3.dist-info//extra",
            "fastmixture2-1.2.3.dist-info\\..\\outside",
        ):
            with self.subTest(path=name), self.assertRaisesRegex(ValueError, "Invalid wheel path"):
                self.checkWheel((name,))
        del self.files["fastmixture2/em.so"]
        with self.assertRaisesRegex(ValueError, "Invalid wheel package files"):
            self.checkWheel(("fastmixture2.libs/libgomp-7d204283.so.1.0.0",))


if __name__ == "__main__":
    unittest.main()
