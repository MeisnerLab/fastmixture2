"""Regression tests for the command-line workflow."""

__author__ = "Jonas Meisner"

import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import run_tests
from helpers import makeFixture, makeLikelihoodFixture, packGenotypes, writeBeagle, writePlink

from fastmixture2 import defaults, functions, kernels, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import THREAD_ENV, buildParser

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check command-line settings and outputs
class CliTest(unittest.TestCase):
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
                        for K in (1, 2, 128, 129):
                            args = parser.parse_args(
                                [src, str(path), "--K", str(K)] + mode + (["--gpu"] if cuda else [])
                            )
                            with self.subTest(src=src, mode=mode, cuda=cuda, K=K):
                                if K in (1, 129):
                                    with (
                                        patch.object(app.os.path, "isfile") as read,
                                        self.assertRaisesRegex(ValueError, "K=2..128"),
                                    ):
                                        app._validateArgs(args)
                                    read.assert_not_called()
                                else:
                                    app._validateArgs(args)

    def test_component_count_requires_an_integer(self):
        for K in (2, np.int32(2), np.int64(128), np.uint64(128)):
            with self.subTest(K=K):
                self.assertEqual(defaults.validateK(K), int(K))
        for K in (True, np.bool_(True), 2.0, np.float64(128), float("nan"), "3", 0, 129):
            with self.subTest(K=K), self.assertRaisesRegex(ValueError, "K=2..128"):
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
            60_000: 60_000,
            100_000: 100_000,
            400_000: 100_000,
            1_000_000: 100_000,
        }
        for M, expected in m_ref.items():
            self.assertEqual(defaults.initializationMarkerCount(M), expected)
        self.assertEqual(defaults.INITIALIZATION_MARKERS, 100_000)
        self.assertEqual(defaults.SVD_POWER_ITERATIONS, 5)
        self.assertEqual(defaults.HYBRID_BATCHES, 32)
        self.assertEqual(defaults.HYBRID_WARM_ITERATIONS, 2)
        self.assertEqual(defaults.hybridBatches(2_499), 1)
        self.assertEqual(defaults.hybridBatches(2_500), 2)
        self.assertEqual(defaults.hybridBatches(1_000_000), 32)
        self.assertEqual(defaults.GPU_SQP_EXACT_POLISH_ITERATIONS, 2)
        self.assertEqual(defaults.K_MAX, 128)
        self.assertEqual(defaults.SQP_MARKER_CHUNK, 65_536)
        self.assertEqual(defaults.sqpMarkerChunk(1_000_000, 3), 65_536)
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
        gl_cfg = app.methodInfo(
            gl_args, False, "unsupervised", defaults.LIKELIHOOD_PROGRESS_INTERVAL
        )
        self.assertIn("Progress: Every 5 accepted iterations", gl_cfg)
        gl_cfg = app.methodInfo(gl_args, True, "unsupervised", 5)
        self.assertIn(
            "CUDA warm-up: marker-window EM/QN | float64 probabilities | float32 statistics",
            gl_cfg,
        )
        self.assertIn("CUDA refinement: Q-first SQP/ZAL | exact EM/QN rescue", gl_cfg)
        self.assertIn("CUDA SQP statistics: float64", gl_cfg)
        self.assertFalse(any("adaptive" in row for row in gl_cfg))
        gpu_args = buildParser().parse_args(["--bfile", "panel", "--K", "3", "--gpu"])
        gpu_cfg = app.methodInfo(gpu_args, True, "unsupervised", 1)
        self.assertIn("SVD markers: <= 100,000", gpu_cfg)
        self.assertIn("SVD power iterations: 5", gpu_cfg)
        self.assertIn("SVD marker selection: deterministic physical-order midpoints", gpu_cfg)
        self.assertIn("CUDA warm-up: disabled", gpu_cfg)
        self.assertIn("CUDA float32 SQP statistics: adaptive", gpu_cfg)
        proj_args = buildParser().parse_args(
            ["--bfile", "panel", "--K", "3", "--gpu", "--projection", "reference.P"]
        )
        proj_cfg = app.methodInfo(proj_args, True, "projection", 1)
        self.assertIn("CUDA warm-up: disabled", proj_cfg)
        self.assertIn("CUDA float32 fixed-P SQP statistics: adaptive", proj_cfg)
        self.assertIn("Annotated projection A/T and C/G variants: rejected", proj_cfg)
        self.assertIn("Fixed-P SQP/ZAL depth: 3", proj_cfg)
        proj_args.allow_ambiguous = True
        proj_cfg = app.methodInfo(proj_args, True, "projection", 1)
        self.assertIn(
            "Annotated projection A/T and C/G variants: listed allele order trusted", proj_cfg
        )
        cv_args = buildParser().parse_args(["--bfile", "panel", "--K", "3", "--cv", "5"])
        fast = app.methodInfo(cv_args, False, "unsupervised", 1)
        self.assertIn(
            "Cross-validation: Genotype-entry masked | Full-data P/Q warm start (approximate)", fast
        )
        exact_args = buildParser().parse_args(
            ["--bfile", "panel", "--K", "3", "--cv", "5", "--exact-cv"]
        )
        exact = app.methodInfo(exact_args, False, "unsupervised", 1)
        self.assertIn(
            "Cross-validation: Genotype-entry masked | Independent masked SVD/ALS (leakage-free)",
            exact,
        )
        boot_args = buildParser().parse_args(["--bfile", "panel", "--K", "3", "--bootstrap"])
        boot = app.methodInfo(boot_args, False, "unsupervised", 1)
        self.assertEqual(boot_args.bootstrap, 200)
        self.assertIn("Bootstrap uncertainty: 200 moving-block replicates", boot)
        self.assertIn("Bootstrap blocks: Average 10 cM from BIM", boot)
        self.assertIn("Bootstrap layout: Chromosome-stratified from BIM", boot)
        self.assertIn("Bootstrap refit iterations: 3", boot)
        self.assertIn("Bootstrap refits: CPU weighted SQP/ZAL | EM rescue", boot)
        self.assertIn(
            "Bootstrap refits: CUDA weighted SQP/ZAL | EM rescue",
            app.methodInfo(boot_args, True, "unsupervised", 1),
        )
        gl_boot_args = buildParser().parse_args(
            ["--beagle", "panel.gz", "--K", "3", "--bootstrap", "--bootstrap-block", "10"]
        )
        gl_boot = app.methodInfo(gl_boot_args, False, "unsupervised", 5)
        self.assertIn("Bootstrap layout: Ordered Beagle marker stream", gl_boot)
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
                    "--genotype-storage",
                    "packed",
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
                    "fastmixture2 v2.0.0\nUnsupervised mode\n"
                    "K=3, seed=42, threads=1, device=CPU\n"
                    "------------------------------------------------------\n"
                )
            )
            self.assertNotIn("J. Meisner", text)
            self.assertIn("Loaded PLINK files.", text)
            self.assertIn("Data size: 40 samples, 80 SNPs.", text)
            self.assertIn("\nInitialization and warm-up:\nSVD/ALS initialization.", text)
            self.assertIn("Initial log-like:", text)
            self.assertNotIn("\nMode:", text)
            self.assertNotIn("\nDevice:", text)
            self.assertIn("(1)\tLog-like:", text)
            self.assertIn("Final log-likelihood:", text)
            self.assertIn("\n\nEstimating Q and P", text)
            self.assertIn("\n\nTotal elapsed time:", text)
            self.assertIn("Saved Q matrix as", text)
            self.assertFalse(any((line.startswith((" ", "\t")) for line in text.splitlines())))
            self.assertNotIn("source:", text)
            self.assertNotIn("storage:", text)
            log_path = Path(f"{output}.K3.s42.log")
            self.assertIn(f"Saved log file as {log_path}", text)
            log_text = log_path.read_text()
            sections = ("Options:", "Method:", "Data:", "Runtime:", "Results:", "Output:")
            self.assertEqual(
                [log_text.index(section) for section in sections],
                sorted((log_text.index(section) for section in sections)),
            )
            self.assertIn("\tProgress: Every accepted iteration\n", log_text)
            self.assertIn(f"\tSource: {prefix}.bed\n", log_text)
            self.assertIn("\tStorage: Packed 2-bit\n", log_text)
            self.assertIn("\tOptimizer: Bounded SQP/ZAL", log_text)
            self.assertIn("\tStatus: Iteration limit\n", log_text)
            self.assertIn("\tFinal log-likelihood: -3,", log_text)
            with np.load(ckpt, allow_pickle=False) as saved:
                self.assertEqual(int(saved["iteration"]), 1)
                val = log_text.split("\tFinal log-likelihood: ", 1)[1].splitlines()[0]
                self.assertEqual(float(val.replace(",", "")), float(saved["likelihood"]))

            second = parser.parse_args(
                [
                    "--bfile",
                    str(prefix),
                    "--K",
                    "3",
                    "--iter",
                    "1",
                    "--genotype-storage",
                    "packed",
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
        parser, fit = buildParser(), functions.hybridRun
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
                if not gl:
                    args += ["--genotype-storage", "packed"]
                for mode in ("supervised", "projection"):
                    with self.subTest(likelihood=gl, mode=mode):
                        fixed = mode == "projection"
                        ckpt = root / f"{mode}.npz"
                        option = [f"--{mode}", str(pth if fixed else yth)]
                        saved, results = None, []

                        ### Run the real optimizer and inspect the resumed accepted state
                        def inspect(data, p, q, nr, lab, rng, run, fixed=False):
                            if saved is not None:
                                np.testing.assert_array_equal(p, p0 if fixed else saved[0])
                                np.testing.assert_array_equal(q, saved[1])
                                self.assertEqual(run["off"], 1)
                                self.assertAlmostEqual(run["L0"], saved[2], places=8)
                            before = kernels.loglikeMissing(data, p, q)
                            res = fit(data, p, q, nr, lab, rng, run, fixed=fixed)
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
                            with (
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
            functions.printTiming("Mini-batch QN warm-up (2 epochs).", 3.0)
            functions.printProgress(1, -1234.5, 4.0)
        rows = console.getvalue().splitlines()
        cols = [len(row.rsplit("(", 1)[0].expandtabs(8)) for row in rows]
        self.assertEqual(cols, [48, 48, 48, 48])

    def test_console_numbers_use_digit_grouping(self):
        console = StringIO()
        with redirect_stdout(console):
            functions.printProgress(1_000, -1_234_567.8, 1_234.5)
        self.assertIn("(1,000)\tLog-like: -1,234,567.8", console.getvalue())
        self.assertNotIn("dL:", console.getvalue())
        self.assertIn("(1,234.5s)", console.getvalue())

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
                "Converged!",
                "Iteration limit reached.",
                "Optimization stalled. Returning the best accepted estimate.",
                "Numerical failure. Returning the best accepted estimate.",
            ],
        )

    def test_genotype_progress_reports_per_iteration_time(self):
        p, q = P.copy(), Q.copy()

        ### Return one controlled improving SQP candidate
        def candidate(_G, p0, q0, p1, _p2, q1, _q2, *_args):
            p1[:] = p0
            q1[:] = q0
            return p1, q1, candidate.L + 1.0

        candidate.L = 0.0

        ### Advance the controlled likelihood
        def advancing(*args, **_kwargs):
            out = candidate(*args)
            candidate.L = out[2]
            return out

        calls = []
        with (
            patch.object(functions, "_sqpCandidate", side_effect=advancing),
            patch.object(functions, "time", side_effect=(0.0, 1.0, 3.0, 6.0, 10.0)),
            patch.object(functions, "printProgress", side_effect=lambda *x: calls.append(x)),
            redirect_stdout(StringIO()),
        ):
            functions.sqpRun(
                G, p, q, np.full(N, 2.0 * M), None, {"iter": 3, "tole": 0.0, "check": 1}, L0=0.0
            )
        self.assertEqual([x[0] for x in calls], [1, 2, 3])
        self.assertEqual([x[2] for x in calls], [1.0, 2.0, 3.0])

    def test_sqp_checkpoint_callback_receives_restored_best_estimate(self):
        p = P.copy()
        q = Q.copy()
        q_nrm = np.full(N, 2.0 * M)
        saved = []

        ### Record one accepted checkpoint state
        def saveAccepted(p_cur, q_cur, L, it):
            saved.append((p_cur.copy(), q_cur.copy(), L, it))

        res = functions.sqpRun(
            G,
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
        self.assertEqual(args.genotype_storage, "auto")
        self.assertFalse(args.gpu)
        self.assertFalse(args.exact_cv)
        gpu_args = parser.parse_args(["--bfile", "panel", "--K", "5", "--gpu"])
        self.assertTrue(gpu_args.gpu)
        cv_args = parser.parse_args(["--bfile", "panel", "--K", "5", "--cv", "5", "--exact-cv"])
        self.assertTrue(cv_args.exact_cv)

    def test_allow_ambiguous_requires_projection(self):
        args = buildParser().parse_args(["--bfile", "panel", "--K", "5", "--allow-ambiguous"])
        with self.assertRaisesRegex(ValueError, "requires --projection"):
            app._validateArgs(args)

    def test_initialization_rejects_invalid_explicit_profile_settings(self):
        geno = packGenotypes(G)
        with self.assertRaises(ValueError):
            utils.initializeUnsupervised(geno, K, np.random.default_rng(31), marker_count=0)
        with self.assertRaises(ValueError):
            utils.initializeUnsupervised(geno, K, np.random.default_rng(31), power_iterations=-1)

    def test_hybrid_warm_phase_uses_one_check_and_restores_checkpoint(self):
        p, q = P.copy(), Q.copy()
        p_ref, q_ref = p.copy(), q.copy()

        ### Degrade one warm state deliberately
        def degrade(_g, p0, q0, *_args, s):
            p0.fill(0.25)
            q0.fill(1.0 / q0.shape[1])

        ### Check the restored state passed to the exact tail
        def inspect_tail(_g, tail_p, tail_q, *_args, L0=None, fixed=False):
            np.testing.assert_array_equal(tail_p, p_ref)
            np.testing.assert_array_equal(tail_q, q_ref)
            self.assertEqual(L0, 10.0)
            tail = _args[-1]
            self.assertEqual(tail["iter"], 3)
            self.assertEqual(tail.get("off", 0), 0)
            return {"like": L0, "iter": 0, "conv": True}

        with (
            patch.object(functions, "quasi", side_effect=degrade),
            patch.object(functions.kernels, "loglike", side_effect=(10.0, 5.0)) as like,
            patch.object(functions, "likelihoodRun", side_effect=inspect_tail),
        ):
            res = functions.hybridRun(
                kernels.likelihoodData(np.eye(3, dtype=np.float32)[G]),
                p,
                q,
                np.full(N, 2.0 * M),
                None,
                np.random.default_rng(73),
                {
                    "iter": 3,
                    "tole": 0.0,
                    "check": 10,
                    "batches": 4,
                    "hybrid_warm_iterations": 2,
                    "hybrid_min_block_markers": 1,
                },
            )

        self.assertEqual(like.call_count, 2)
        self.assertEqual(res["like"], 10.0)

    def test_projection_warm_phase_restores_best_checkpoint(self):
        p = P.copy()
        q = Q.copy()
        p_ref, q_ref = p.copy(), q.copy()

        ### Degrade one projected warm state deliberately
        def degrade(_g, _p, q0, *_args, s):
            q0.fill(1.0 / q0.shape[1])

        ### Check the restored projected state
        def inspect_tail(_g, tail_p, tail_q, *_args, L0=None, fixed=False):
            np.testing.assert_array_equal(tail_p, p_ref)
            np.testing.assert_array_equal(tail_q, q_ref)
            self.assertEqual(L0, 10.0)
            return {"like": L0, "iter": 0, "conv": True}

        with (
            patch.object(functions, "quasi", side_effect=degrade),
            patch.object(functions.kernels, "loglike", side_effect=(10.0, 5.0)),
            patch.object(functions, "likelihoodRun", side_effect=inspect_tail),
        ):
            res = functions.hybridRun(
                kernels.likelihoodData(np.eye(3, dtype=np.float32)[G]),
                p,
                q,
                np.full(N, 2.0 * M),
                None,
                np.random.default_rng(77),
                {
                    "iter": 3,
                    "tole": 0.0,
                    "check": 10,
                    "batches": 4,
                    "hybrid_warm_iterations": 2,
                    "hybrid_min_block_markers": 1,
                },
                fixed=True,
            )

        self.assertEqual(res["like"], 10.0)
        np.testing.assert_array_equal(p, p_ref)
        np.testing.assert_array_equal(q, q_ref)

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
            self.assertIn("fastmixture2 v2.0.0\nSupervised mode\n", console.getvalue())
            q_path = Path(f"{supervised}.K3.s42.Q")
            p_path = Path(f"{supervised}.K3.s42.P")
            self.assertEqual(q_path.read_text().splitlines()[0], "FID\tIID\tPOP1\tPOP2\tPOP3")
            self.assertEqual(p_path.read_text().splitlines()[0], "SNP\tA1\tA2\tPOP1\tPOP2\tPOP3")
            q = np.loadtxt(q_path, skiprows=1, usecols=range(2, 5))
            np.testing.assert_array_equal(np.argmax(q, axis=1), labels - 1)
            self.assertTrue(np.all(q >= 0.0))
            np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=2e-6)
            self.assertTrue(p_path.is_file())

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
            self.assertIn("fastmixture2 v2.0.0\nProjection mode\n", text)
            self.assertIn(
                "\n\nVariant metadata: variants validated "
                "(0 flipped, 1 strand-ambiguous trusted).\n\n",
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
            self.assertIn(
                "\tAnnotated projection A/T and C/G variants: Listed allele order trusted\n", log
            )


if __name__ == "__main__":
    unittest.main()
