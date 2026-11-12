"""Regression tests for the command-line workflow."""

__author__ = "Jonas Meisner"

import json
import os
import subprocess
import sys
import tempfile
import unittest
import weakref
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import run_tests
from helpers import makeFixture, makeLikelihoodFixture, packGenotypes, writeBeagle, writePlink

from fastmixture2 import __version__, defaults, functions, gpu, kernels, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import THREAD_ENV, buildParser

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check command-line settings and outputs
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
        if os.name != "posix":
            self.skipTest("POSIX permissions required")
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

    def test_component_bounds_are_shared_across_modes_and_backends(self):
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
                    ["--bootstrap", "2", "--bootstrap-block", "10"],
                )
                for mode in modes:
                    for cuda in (False, True):
                        for K in (0, 1, 2, 128, 129):
                            args = parser.parse_args(
                                [src, str(path), "--K", str(K)] + mode + (["--gpu"] if cuda else [])
                            )
                            with self.subTest(src=src, mode=mode, cuda=cuda, K=K):
                                if K in (0, 129):
                                    with (
                                        patch.object(app.os.path, "isfile") as read,
                                        self.assertRaisesRegex(ValueError, "K=1..128"),
                                    ):
                                        app._validateArgs(args)
                                    read.assert_not_called()
                                else:
                                    app._validateArgs(args)

    def test_component_count_requires_an_integer(self):
        for K in (1, np.int32(1), 2, np.int32(2), np.int64(128), np.uint64(128)):
            with self.subTest(K=K):
                self.assertEqual(defaults.validateK(K), int(K))
        for K in (True, np.bool_(True), 2.0, np.float64(128), float("nan"), "3", 0, 129):
            with self.subTest(K=K), self.assertRaisesRegex(ValueError, "K=1..128"):
                defaults.validateK(K)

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

    def test_cli_sets_threads_before_numerical_imports(self):
        code = """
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
        env = os.environ.copy()
        for key in THREAD_ENV:
            env[key] = "99"
        env["OMP_DYNAMIC"] = "TRUE"
        env["MKL_DYNAMIC"] = "TRUE"
        env["MKL_DOMAIN_NUM_THREADS"] = "MKL_BLAS=99"
        res = subprocess.run(
            [sys.executable, "-c", code], env=env, text=True, capture_output=True, check=True
        )
        expected = "0 " + " ".join(["7"] * len(THREAD_ENV)) + " FALSE FALSE 0"
        self.assertEqual(res.stdout.strip(), expected)

    def test_workflow_sets_threads_before_numerical_imports(self):
        code = """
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
        res = subprocess.run(
            [sys.executable, "-c", code], env=env, text=True, capture_output=True, check=True
        )
        self.assertEqual(res.stdout.strip(), "0 " + " ".join(["5"] * len(THREAD_ENV)))

    def test_production_settings_are_centralized(self):
        m_ref = {
            40_000: 40_000,
            60_000: 50_000,
            100_000: 50_000,
            400_000: 50_000,
            1_000_000: 50_000,
        }
        for M, expected in m_ref.items():
            self.assertEqual(defaults.initializationMarkerCount(M), expected)
        self.assertEqual(defaults.INITIALIZATION_MARKERS, 50_000)
        self.assertEqual(defaults.SVD_POWER_ITERATIONS, 10)
        self.assertEqual(defaults.GPU_SVD_MIN_SAMPLES, 256)
        self.assertEqual(defaults.GPU_SQP_EXACT_POLISH_ITERATIONS, 2)
        self.assertEqual(defaults.K_MAX, 128)
        self.assertEqual(defaults.SQP_MARKER_CHUNK, 65_536)
        self.assertEqual(defaults.sqpMarkerChunk(1_000_000, 3), 65_536)
        for k in (1, 5, 10, 16, 17, 32, 128):
            n = 16_384 if k <= 16 else 4_096
            self.assertEqual(defaults.sqpSampleChunk(100_000, k), n)
            self.assertEqual(defaults.sqpSampleChunk(137, k), 137)
            self.assertEqual(defaults.sqpSampleChunk(100_000, k, 73), 73)
            n = defaults.sqpSampleChunk(1_000_000, k, 1_000_000)
            self.assertLessEqual(n * 8 * k * (k + 1), defaults.SQP_SAMPLE_WORKSPACE_BYTES)
        for k in (3, 16, defaults.K_MAX):
            chunk = defaults.sqpMarkerChunk(1_000_000, k)
            b = (k * k + k) * 8
            self.assertLessEqual(chunk * b, defaults.SQP_MARKER_WORKSPACE_BYTES)
        self.assertEqual(defaults.ZAL_DEPTH, 3)
        self.assertEqual(defaults.GPU_TILE_BYTES, 512 << 20)
        self.assertEqual(defaults.GPU_MIN_TILE_BYTES, 128 << 20)
        self.assertEqual(defaults.GPU_PREFETCH_MIN_TILES, 3)
        self.assertEqual(defaults.gpuTileBytes(512 << 20), 128 << 20)
        self.assertEqual(defaults.gpuTileBytes(2 << 30), 256 << 20)
        self.assertEqual(defaults.gpuTileBytes(64 << 30), 512 << 20)
        self.assertEqual(defaults.gpuTileBytes(64 << 30, 64 << 20), 64 << 20)
        self.assertEqual(defaults.LIKELIHOOD_TRUST_RADIUS, 0.02)
        self.assertEqual(defaults.LIKELIHOOD_BACKTRACK_STEPS, 3)
        self.assertEqual(defaults.LIKELIHOOD_CONVERGENCE_WINDOW, 10)
        self.assertEqual(defaults.GENOTYPE_PROGRESS_INTERVAL, 1)
        self.assertEqual(defaults.LIKELIHOOD_PROGRESS_INTERVAL, 5)
        self.assertEqual(defaults.BOOT_REPLICATES, 200)
        self.assertEqual(defaults.BOOT_ITERATIONS, 3)
        self.assertEqual(defaults.BOOT_BLOCK_CM, 10.0)
        gl_args = buildParser().parse_args(["--beagle", "panel.gz", "--K", "3"])
        gl_cfg = app.methodInfo(gl_args, False, "unsupervised")
        self.assertIn("Objective: genotype marginal likelihood", gl_cfg)
        self.assertIn("Convergence: 10-iteration window | independent float64 EM check", gl_cfg)
        gpu_args = buildParser().parse_args(["--bfile", "panel", "--K", "3", "--gpu"])
        gpu_cfg = app.methodInfo(gpu_args, True, "unsupervised")
        self.assertEqual(
            gpu_cfg,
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
        proj_args = buildParser().parse_args(
            ["--bfile", "panel", "--K", "3", "--gpu", "--projection", "reference.P"]
        )
        self.assertEqual(
            app.methodInfo(proj_args, True, "projection"),
            ["Input: Called genotypes", "Mode: Projection", "Device: CUDA"],
        )
        boot_args = buildParser().parse_args(["--bfile", "panel", "--K", "3", "--bootstrap"])
        self.assertEqual(boot_args.bootstrap, 200)
        self.assertEqual(defaults.svdMarkerChunk(2_504), 4_096)
        self.assertLessEqual(
            defaults.svdMarkerChunk(500_000) * 500_000 * 4, defaults.SVD_WORKSPACE_BYTES
        )

    def test_atomic_checkpoint_roundtrip_preserves_accepted_state(self):
        with tempfile.TemporaryDirectory() as dr:
            path = Path(dr) / "fit.checkpoint.npz"
            app.saveCheckpoint(path, P, Q, -1234.5, 27, "unsupervised", 42)
            p, q, L, it = app.loadCheckpoint(path, M, N, K, "unsupervised", 42)
            np.testing.assert_array_equal(p, P)
            np.testing.assert_array_equal(q, Q)
            self.assertEqual(L, -1234.5)
            self.assertEqual(it, 27)

            try:
                app.loadCheckpoint(path, M, N, K, "unsupervised", 42, "different input")
            except ValueError as err:
                self.assertEqual(str(err), "Checkpoint inputs do not match the analysis")
            else:
                raise AssertionError("Expected checkpoint input validation failure")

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
            self.assertIn("Reading data...\rLoaded PLINK files.", text)
            self.assertIn("Data size: 40 samples, 80 SNPs.", text)
            self.assertIn("\nInitialization:\nSVD/ALS initialization.", text)
            self.assertIn("SVD/ALS initialization.\rSVD/ALS initialization.", text)
            self.assertNotIn("SVD range", text)
            self.assertIn("Initial log-likelihood:", text)
            self.assertNotIn("\nMode:", text)
            self.assertNotIn("\nDevice:", text)
            self.assertIn("(1)\tLog-like:", text)
            self.assertIn("Final log-likelihood:", text)
            self.assertIn("\n\nEstimating Q and P using bounded SQP/ZAL on CPU.\n", text)
            self.assertIn("\n\nTotal elapsed time:", text)
            self.assertIn("Saved Q matrix as", text)
            self.assertFalse(any((line.startswith((" ", "\t")) for line in text.splitlines())))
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
                sorted((log_text.index(section) for section in sections)),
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

                        ### Run the real optimizer and inspect the resumed accepted state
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

    def test_console_timings_share_one_tab_stop(self):
        console = StringIO()
        with redirect_stdout(console):
            functions.printTiming("Loaded PLINK files.", 1.0)
            functions.printTiming("SVD/ALS initialization.", 2.0)
            functions.printTiming("Exact SQP/ZAL refinement.", 3.0)
            functions.printProgress(1, -1234.5, 4.0)
        rows = console.getvalue().splitlines()
        cols = [len(row.rsplit("(", 1)[0].expandtabs(8)) for row in rows]
        self.assertEqual(cols, [48, 48, 48, 48])

    def test_console_numbers_omit_digit_grouping(self):
        console = StringIO()
        with redirect_stdout(console):
            functions.printProgress(1_000, -1_234_567.8, 1_234.5)
        self.assertIn("(1000)\tLog-like: -1234567.800000", console.getvalue())
        self.assertNotIn("dL:", console.getvalue())
        self.assertIn("(1234.5s)", console.getvalue())

    def test_console_status_distinguishes_iteration_limit(self):
        console = StringIO()
        with redirect_stdout(console):
            functions.printStatus("converged")
            functions.printStatus("iteration limit")
            functions.printStatus("stalled optimization")
            functions.printStatus("numerical failure")
        self.assertEqual(
            console.getvalue().splitlines(),
            [
                "Converged.",
                "Iteration limit reached.",
                "Optimization stalled. Returning the best accepted estimate.",
                "Numerical failure. Returning the best accepted estimate.",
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
                        patch.object(gpu, "_fitNormalization", return_value=M * N),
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

        ### Record one accepted checkpoint state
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

    def test_cli_defaults_and_mode_controls(self):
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
        gpu_args = parser.parse_args(["--bfile", "panel", "--K", "5", "--gpu"])
        self.assertTrue(gpu_args.gpu)
        cv_args = parser.parse_args(["--bfile", "panel", "--K", "5", "--cv", "5", "--exact-cv"])
        self.assertTrue(cv_args.exact_cv)

    def test_random_initialization_rejects_fixed_information_modes(self):
        parser = buildParser()
        for mode in ("--supervised", "--projection"):
            args = parser.parse_args(
                ["--bfile", "panel", "--K", "3", "--random-init", mode, "reference"]
            )
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "unsupervised mode"):
                app._validateArgs(args)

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

                ### Verify checkpoint estimates reach the real optimizer unchanged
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

    def test_cli_rejects_removed_genotype_storage_option(self):
        parser = buildParser()
        self.assertNotIn("--genotype-storage", parser.format_help())
        for storage in ("auto", "decoded", "packed"):
            with self.subTest(storage=storage), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as err:
                    parser.parse_args(
                        ["--bfile", "panel", "--K", "3", "--genotype-storage", storage]
                    )
                self.assertEqual(err.exception.code, 2)

    def test_allow_ambiguous_requires_projection(self):
        args = buildParser().parse_args(["--bfile", "panel", "--K", "5", "--allow-ambiguous"])
        with self.assertRaisesRegex(ValueError, "requires --projection"):
            app._validateArgs(args)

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


if __name__ == "__main__":
    unittest.main()
