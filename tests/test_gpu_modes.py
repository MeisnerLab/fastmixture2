"""End-to-end CUDA tests for analysis modes, CLI workflows, checkpoints, and convergence."""

__author__ = "Jonas Meisner"

import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import (
    assertValid,
    calledToLikelihood,
    cudaSession,
    makeFixture,
    makeGlFixture,
    makeLikelihoodFixture,
    packGenotypes,
    supervisedQ,
    writeBeagle,
    writePlink,
)

from fastmixture2 import defaults, functions, gpu, kernels, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Build called and likelihood panels with missing observations
def _fixture(K, M=79, N=47, seed=928):
    rng = np.random.default_rng(seed)
    p, q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
    p[0], p[1] = 1e-5, 1.0 - 1e-5
    x = rng.binomial(2, p @ q.T).astype(np.uint8)
    x[::11, ::7] = 9
    return x, kernels.likelihoodData(calledToLikelihood(x, 0.01)), p, q


### Check end-to-end CUDA fits, checkpoints, CV, and CLI workflows
class GpuModesTest(unittest.TestCase):
    def test_cli_random_starts_match_on_cpu_and_cuda(self):
        with cudaSession():
            parser, fit = buildParser(), functions.hybridRun
            x, gl, _, _ = _fixture(4)
            with tempfile.TemporaryDirectory() as dr:
                root = Path(dr)
                bed, beagle = root / "panel", root / "panel.beagle.gz"
                writePlink(bed, x)
                writeBeagle(beagle, gl["data"])
                for option, src in (("--bfile", bed), ("--beagle", beagle)):
                    starts = []
                    for cuda in (False, True):
                        with self.subTest(input=option, cuda=cuda):
                            out = root / f"{src.name}.{'cuda' if cuda else 'cpu'}"
                            args = [
                                option,
                                str(src),
                                "--K",
                                "4",
                                "--random-init",
                                "--threads",
                                os.environ.get("OMP_NUM_THREADS", "1"),
                                "--iter",
                                "4",
                                "--tole",
                                "0",
                                "--out",
                                str(out),
                            ]
                            if cuda:
                                args.append("--gpu")
                            seen = []

                            def inspect(G, p, q, nr, y, run, fixed=False):
                                p0, q0 = utils.initializeRandom(G, 4, np.random.default_rng(42))
                                np.testing.assert_array_equal(p, p0)
                                np.testing.assert_array_equal(q, q0)
                                self.assertEqual(
                                    (p.dtype, q.dtype, run["gpu"]), (np.float64, np.float64, cuda)
                                )
                                starts.append((p.copy(), q.copy()))
                                before = kernels.loglikeMissing(G, p, q)
                                res = fit(G, p, q, nr, y, run, fixed=fixed)
                                assertValid(p, q)
                                self.assertTrue(np.isfinite(res["like"]))
                                self.assertGreaterEqual(res["like"], before - 1e-7)
                                np.testing.assert_allclose(
                                    res["like"],
                                    kernels.loglikeMissing(G, p, q),
                                    atol=1e-7,
                                    rtol=1e-12,
                                )
                                self.assertNotEqual(res["status"], "numerical failure")
                                seen.append(res)
                                return res

                            console = StringIO()
                            with (
                                patch.object(functions, "hybridRun", side_effect=inspect),
                                patch.object(
                                    utils,
                                    "initializeUnsupervised",
                                    side_effect=AssertionError("CPU SVD called"),
                                ),
                                patch.object(
                                    gpu,
                                    "initializeUnsupervised",
                                    side_effect=AssertionError("CUDA SVD called"),
                                ),
                                redirect_stdout(console),
                            ):
                                app.main(parser.parse_args(args))
                            self.assertEqual(len(seen), 1)
                            text = Path(f"{out}.K4.s42.log").read_text()
                            self.assertIn("Random initialization.", console.getvalue())
                            self.assertIn("Random initialization:", text)
                            self.assertNotIn("SVD/ALS", console.getvalue())
                            self.assertNotIn("SVD/ALS", text)
                    np.testing.assert_array_equal(starts[0][0], starts[1][0])
                    np.testing.assert_array_equal(starts[0][1], starts[1][1])

    def test_full_fits_preserve_precision_and_constraints_across_modes(self):
        with cudaSession() as cp:
            select, sqp, em = gpu._selectBackend, gpu._sqpProposal, gpu._gpuEmProposal
            for K, M, N in (
                (1, 79, 47),
                (3, 79, 47),
                (4, 79, 47),
                (8, 257, 263),
                (9, 79, 47),
                (16, 769, 773),
                (17, 79, 47),
            ):
                x, gl, p0, q0 = _fixture(K, M, N)
                for G in (packGenotypes(x), gl):
                    is_gl = kernels.isLikelihood(G)
                    raw = G["data"].copy()
                    nrm = (
                        np.full(q0.shape[0], 2.0 * p0.shape[0])
                        if is_gl
                        else 2.0 * np.sum(x != 9, axis=0)
                    )
                    for stream in (False, True):
                        for mode in ("unsupervised", "supervised", "projection"):
                            with self.subTest(K=K, gl=is_gl, stream=stream, mode=mode):
                                fixed, y = mode == "projection", None
                                if mode == "supervised":
                                    y = np.zeros(q0.shape[0], np.uint8)
                                    y[:K] = np.arange(1, K + 1)
                                p, q = p0.copy(), q0.copy()
                                qr = supervisedQ(cp, q, y) if y is not None else q.copy()
                                if fixed:
                                    p.flags.writeable = False
                                start = kernels.loglikeMissing(G, p, qr)
                                states, phases, backends = [], [], []

                                def backend(cp, np, G, P, Q, run, gl=False, fixed=False, y=None):
                                    if stream:
                                        fn = (
                                            gpu._likelihoodStreamedBackend
                                            if gl
                                            else gpu._streamedBackend
                                        )
                                        d = fn(
                                            cp,
                                            np,
                                            G,
                                            P,
                                            Q,
                                            max_bytes=11 * G["data"][0].nbytes,
                                            prefetch=False,
                                            exact=True,
                                            fixed=fixed,
                                            mixed=True,
                                            supervision=gpu._supervisionBytes(np, y),
                                        )
                                        d = gpu._prepareOptimizer(d, y, fixed)
                                    else:
                                        d = select(cp, np, G, P, Q, run, gl=gl, fixed=fixed, y=y)
                                    backends.append(
                                        (
                                            d["mode"],
                                            d.get("blas") is not None,
                                            d.get("tiled") is not None,
                                        )
                                    )
                                    return d

                                def step(*args, **kwargs):
                                    phases.append(("sqp", bool(args[10])))
                                    return sqp(*args, **kwargs)

                                def candidate(*args, **kwargs):
                                    phases.append(("em", False))
                                    return em(*args, **kwargs)

                                def save(p, q, L, it):
                                    exact = kernels.loglikeMissing(G, p, q)
                                    np.testing.assert_allclose(L, exact, atol=1e-7, rtol=1e-12)
                                    assertValid(p, q)
                                    if fixed:
                                        np.testing.assert_array_equal(p, p0)
                                    if y is not None:
                                        np.testing.assert_array_equal(q[y > 0], qr[y > 0])
                                    states.append((it, exact))

                                runtime = []
                                run = {
                                    "iter": 14,
                                    "tole": 0.0,
                                    "check": 100,
                                    "quiet": True,
                                    "gpu": True,
                                    "save": save,
                                    "L0": kernels.loglikeMissing(G, p, q),
                                    "log": runtime.append,
                                }
                                with (
                                    patch.object(gpu, "_selectBackend", side_effect=backend),
                                    patch.object(gpu, "_sqpProposal", side_effect=step),
                                    patch.object(gpu, "_gpuEmProposal", side_effect=candidate),
                                    patch.object(defaults, "CHECKPOINT_INTERVAL", 1),
                                ):
                                    res = functions.hybridRun(G, p, q, nrm, y, run, fixed=fixed)
                                target = "Q" if fixed else "Q and P"
                                self.assertEqual(
                                    runtime.count(
                                        f"Optimizer: bounded SQP/ZAL | {target} | EM/QN rescue"
                                    ),
                                    1,
                                )
                                tiles = [s for s in runtime if s.startswith("CUDA tiles:")]
                                self.assertEqual(len(tiles), int(stream))
                                if stream:
                                    self.assertIn("single-buffer", tiles[0])
                                self.assertFalse(
                                    any(s.startswith("CUDA streaming:") for s in runtime)
                                )
                                self.assertEqual(
                                    backends[0][0], "streamed" if stream else "resident"
                                )
                                if not stream and K <= 16:
                                    self.assertEqual(backends[0][1], K >= 4)
                                if K <= 3:
                                    self.assertFalse(backends[0][2])
                                if stream and K >= 4:
                                    self.assertTrue(backends[0][2])
                                if K == 17:
                                    self.assertTrue(backends[0][2])
                                self.assertEqual(states[0][0], 0)
                                self.assertAlmostEqual(states[0][1], start, places=7)
                                self.assertTrue(
                                    all(b[1] >= a[1] - 1e-7 for a, b in zip(states, states[1:]))
                                )
                                self.assertEqual(states[-1][0], res["iter"])
                                np.testing.assert_allclose(
                                    states[-1][1], res["like"], atol=1e-7, rtol=1e-12
                                )
                                self.assertLessEqual(res["iter"], run["iter"])
                                self.assertNotEqual(res["status"], "numerical failure")
                                mixed_flags = [m for _, m in phases]
                                self.assertEqual(phases[0], ("sqp", True))
                                self.assertTrue(any(not m for m in mixed_flags))
                                first_exact = mixed_flags.index(False)
                                self.assertTrue(all(not m for m in mixed_flags[first_exact:]))
                                if len(mixed_flags) >= 3 and not res["conv"]:
                                    self.assertEqual(mixed_flags[-2:], [False, False])
                                np.testing.assert_array_equal(G["data"], raw)

    def test_cross_validation_scores_actual_cuda_fold_fits(self):
        with cudaSession():
            fit = functions.hybridRun
            for K in (2, 4):
                x, gl, p, q = _fixture(K)
                for G in (packGenotypes(x), gl):
                    is_gl = kernels.isLikelihood(G)
                    if K == 2 and not is_gl:
                        continue
                    with self.subTest(K=K, gl=is_gl):
                        p0, q0, seen = p.copy(), q.copy(), []
                        nrm = (
                            np.full(q.shape[0], 2.0 * p.shape[0])
                            if is_gl
                            else 2.0 * np.sum(x != 9, axis=0)
                        )

                        def refit(X, p, q, nrm, y, run, fixed=False):
                            self.assertFalse(run["host_fold_nrm"])
                            res = fit(X, p, q, nrm, y, run, fixed=fixed)
                            np.testing.assert_allclose(
                                res["like"], kernels.loglikeMissing(X, p, q), atol=1e-7, rtol=1e-12
                            )
                            dev, count = kernels.devianceFold(
                                G, p, q, X["fold"], X["folds"], X["fold_seed"]
                            )
                            np.testing.assert_allclose(res["cv_dev"], dev, atol=1e-7, rtol=1e-12)
                            self.assertEqual(res["cv_count"], count)
                            assertValid(p, q)
                            seen.append(X["fold"])
                            return res

                        run = {
                            "cv": 2,
                            "iter": 14 if K == 4 else 1,
                            "tole": 0.0,
                            "check": 100,
                            "quiet": True,
                            "gpu": True,
                        }
                        with (
                            patch.object(functions, "hybridRun", side_effect=refit),
                            redirect_stdout(StringIO()),
                        ):
                            res = app.cvRun(G, p, q, nrm, K, np.random.default_rng(930), run)
                        self.assertEqual(seen, [0, 1])
                        self.assertEqual(len(res["folds"]), 2)
                        self.assertEqual(
                            res["metric"],
                            "negative log-likelihood" if is_gl else "binomial deviance",
                        )
                        self.assertTrue(np.isfinite(res["avg"]) and np.isfinite(res["std"]))
                        np.testing.assert_array_equal(p, p0)
                        np.testing.assert_array_equal(q, q0)

    def test_cli_initializes_supervised_and_projection_cuda_modes(self):
        with cudaSession() as cp:
            x, gl, p, q = _fixture(4)
            y = np.zeros(q.shape[0], np.uint8)
            y[:4] = np.arange(1, 5)
            qr = supervisedQ(cp, q, y)
            with tempfile.TemporaryDirectory() as dr:
                root = Path(dr)
                bed, beagle, labels = root / "panel", root / "panel.beagle.gz", root / "labels"
                writePlink(bed, x)
                writeBeagle(beagle, gl["data"])
                np.savetxt(labels, y, fmt="%d")
                for option, src in (("--bfile", bed), ("--beagle", beagle)):
                    ref = root / ("gl.P" if option == "--beagle" else "called.P")
                    rows = utils.variantRows(**{"beagle" if option == "--beagle" else "bfile": src})
                    utils.saveP(ref, p, rows=rows)
                    for mode in ("supervised", "projection"):
                        with self.subTest(input=option, mode=mode):
                            out = root / f"{src.name}.{mode}"
                            ckpt = Path(f"{out}.checkpoint.npz")
                            args = [
                                option,
                                str(src),
                                "--K",
                                "4",
                                "--gpu",
                                "--threads",
                                "2",
                                "--iter",
                                "14",
                                "--tole",
                                "0",
                                "--write-info",
                                "--out",
                                str(out),
                                "--checkpoint",
                                str(ckpt),
                                f"--{mode}",
                                str(ref if mode == "projection" else labels),
                            ]
                            code = "from fastmixture2.main import main\nmain()\n"
                            res = subprocess.run(
                                [sys.executable, "-c", code, *args],
                                cwd=root,
                                env=os.environ.copy(),
                                text=True,
                                capture_output=True,
                                timeout=120,
                            )
                            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                            self.assertIn(f"{mode.capitalize()} mode", res.stdout)
                            text = Path(f"{out}.K4.s42.log").read_text()
                            self.assertIn("\tDevice: CUDA\n", text)
                            self.assertIn("CUDA backend:", text)
                            target = "Q" if mode == "projection" else "Q and P"
                            self.assertIn(
                                f"Estimating {target} using bounded SQP/ZAL on CUDA.\n", res.stdout
                            )
                            self.assertIn(
                                f"\tOptimizer: Bounded SQP/ZAL | {target} | EM/QN rescue\n", text
                            )
                            self.assertIn("| float64 EM/QN and likelihood checks\n", text)
                            self.assertIn("allocation/transfer", text)
                            self.assertNotIn("Q-first", text)
                            qth, pth = Path(f"{out}.K4.s42.Q"), Path(f"{out}.K4.s42.P")
                            self.assertEqual(
                                qth.read_text().splitlines()[0], "FID\tIID\tPOP1\tPOP2\tPOP3\tPOP4"
                            )
                            qo = np.loadtxt(qth, skiprows=1, usecols=range(2, 6))
                            self.assertEqual(qo.shape, q.shape)
                            self.assertTrue(
                                np.all(np.isfinite(qo)) and np.all((qo >= 0) & (qo <= 1))
                            )
                            np.testing.assert_allclose(qo.sum(axis=1), 1.0, atol=3e-6, rtol=0)
                            self.assertEqual(pth.exists(), mode == "supervised")
                            with np.load(ckpt, allow_pickle=False) as saved:
                                self.assertEqual("P" in saved.files, mode == "supervised")
                                self.assertLessEqual(int(saved["iteration"]), 14)
                                self.assertTrue(np.isfinite(float(saved["likelihood"])))
                                if mode == "supervised":
                                    np.testing.assert_array_equal(saved["Q"][y > 0], qr[y > 0])
                                    assertValid(saved["P"], saved["Q"])

    def test_cuda_grouped_scores_allow_stationary_called_convergence(self):
        with cudaSession():
            m, n, k = 7, 4099, 5
            G = packGenotypes(np.ones((m, n), dtype=np.uint8))
            P, Q = np.full((m, k), 0.5), np.full((n, k), 1.0 / k)
            ref = m * n * np.log(0.25)
            for fixed in (False, True):
                p, q, likes = P.copy(), Q.copy(), []
                run = {
                    "iter": 5,
                    "tole": 1e-9,
                    "check": 100,
                    "quiet": True,
                    "save": lambda _p, _q, L, _it: likes.append(L),
                }
                with self.subTest(fixed=fixed):
                    res = gpu.sqpRun(G, p, q, np.full(n, 2.0 * m), None, run, fixed=fixed)
                    self.assertTrue(res["conv"] and res["status"] == "converged")
                    self.assertLess(res["iter"], run["iter"])
                    self.assertTrue(np.isfinite(res["like"]))
                    self.assertFalse(kernels.scoreImproves(res["like"], likes[0]))
                    np.testing.assert_allclose(res["like"], ref, atol=1e-8, rtol=1e-12)
                    np.testing.assert_allclose(p, P, atol=2e-12, rtol=0.0)
                    np.testing.assert_allclose(q, Q, atol=2e-12, rtol=0.0)
                    assertValid(p, q)

    def test_cuda_checkpoints_preserve_accepted_parameters_on_resume(self):
        with cudaSession():
            called, gl, P, Q = makeLikelihoodFixture(M=31, N=13, K=3)
            for likelihood in (False, True):
                for fixed in (False, True):
                    with (
                        self.subTest(likelihood=likelihood, fixed=fixed),
                        tempfile.TemporaryDirectory() as dr,
                    ):
                        G = gl if likelihood else packGenotypes(called)
                        fn = gpu.likelihoodRun if likelihood else gpu.sqpRun
                        mode = "projection" if fixed else "unsupervised"
                        path = Path(dr) / "fit.ckpt"
                        seen = []

                        def save(p, q, L, it):
                            assertValid(p, q)
                            self.assertAlmostEqual(L, kernels.loglikeMissing(G, p, q), places=8)
                            app.saveCheckpoint(path, p, q, L, it, mode, 1, "fixture")
                            seen.append((it, L))

                        p, q = P.copy(), Q.copy()
                        run = {"iter": 3, "tole": 0.0, "check": 100, "quiet": True, "save": save}
                        nrm = np.full(13, 62.0)
                        with patch.object(defaults, "CHECKPOINT_INTERVAL", 1):
                            res = fn(G, p, q, nrm, None, run, fixed=fixed)
                            a, b, L, it = app.loadCheckpoint(path, 31, 13, 3, mode, 1, "fixture")
                            self.assertEqual((L, it), (res["like"], res["iter"]))
                            np.testing.assert_array_equal(b, q)
                            if fixed:
                                self.assertIsNone(a)
                                np.testing.assert_array_equal(p, P)
                                a = P.copy()
                            else:
                                np.testing.assert_array_equal(a, p)
                            run.update(iter=2, off=it)
                            resumed = fn(G, a, b, nrm, None, run, L0=L, fixed=fixed)
                        self.assertGreater(resumed["iter"], it)
                        self.assertGreaterEqual(resumed["like"], L)
                        self.assertTrue(
                            all(y[0] >= x[0] and y[1] >= x[1] for x, y in zip(seen, seen[1:]))
                        )
                        a, b, L, it = app.loadCheckpoint(path, 31, 13, 3, mode, 1, "fixture")
                        self.assertEqual((L, it), (resumed["like"], resumed["iter"]))
                        with np.load(path, allow_pickle=False) as dat:
                            self.assertEqual("P" in dat.files, not fixed)

    def test_cuda_bootstrap_handoff_when_available(self):
        with cudaSession():
            _, _, _, G, _, Q = makeFixture()
            geno = G[:80, :40]
            with tempfile.TemporaryDirectory() as dr:
                root = Path(dr)
                prefix, out = root / "tiny", root / "gpu"
                bim = "".join(f"1 rs{j} {j / 10} {j + 1} A C\n" for j in range(geno.shape[0]))
                writePlink(prefix, geno, bim=bim)
                args = buildParser().parse_args(
                    [
                        "--bfile",
                        str(prefix),
                        "-k",
                        "3",
                        "--gpu",
                        "--iter",
                        "1",
                        "--bootstrap",
                        "2",
                        "--bootstrap-block",
                        "10",
                        "--no-freqs",
                        "--out",
                        str(out),
                    ]
                )
                with redirect_stdout(StringIO()):
                    app.main(args)
                se = np.loadtxt(f"{out}.K3.s42.Q_se")
                self.assertEqual(se.shape, Q.shape)
                self.assertTrue(np.all(np.isfinite(se)))

    def test_high_k_initialization_and_optimizer_fits(self):
        with cudaSession():
            for gl in (False, True):
                x, g_gl, p0, q0 = _fixture(128, M=151, N=157, seed=72)
                G = g_gl if gl else packGenotypes(x)
                with self.subTest(init_gl=gl), patch.object(defaults, "ALS_MAX_ITERATIONS", 2):
                    pi, qi = gpu.initializeUnsupervised(
                        G, 128, np.random.default_rng(39), strict=False
                    )
                    self.assertEqual((pi.shape, qi.shape), ((151, 128), (157, 128)))
                    assertValid(pi, qi)
                for fixed in (False, True):
                    p, q = p0.copy(), q0.copy()
                    initial = kernels.loglikeMissing(G, p, q)
                    seen = []
                    run = {
                        "iter": 3,
                        "tole": 1e-9,
                        "check": 1,
                        "quiet": True,
                        "save": lambda _p, _q, L, n: seen.append((L, n)),
                    }
                    fn = gpu.likelihoodRun if gl else gpu.sqpRun
                    res = fn(G, p, q, np.full(q.shape[0], 2.0 * p.shape[0]), None, run, fixed=fixed)
                    with self.subTest(gl=gl, fixed=fixed):
                        self.assertGreater(res["like"], initial)
                        self.assertAlmostEqual(
                            res["like"], kernels.loglikeMissing(G, p, q), places=8
                        )
                        self.assertTrue(all(np.isfinite(L) for L, _ in seen))
                        self.assertTrue(all(a[0] <= b[0] for a, b in zip(seen, seen[1:])))
                        assertValid(p, q)


### Check supervised label invariants with real CUDA scores and CPU EM rescue
class CudaSupervisionTest(unittest.TestCase):
    def _fixture(self, K):
        g, G, P, Q = makeLikelihoodFixture(M=43, N=19, K=K)
        y = np.zeros(Q.shape[0], dtype=np.uint8)
        y[::5] = np.resize(np.array([1, K], dtype=np.uint8), y[::5].shape)
        return g, G, P, Q, y

    def test_gl_initial_score_restores_labels_in_all_storage_modes(self):
        with cudaSession() as cp:
            for K in (3, 17):
                _, G, P, Q, y = self._fixture(K)
                ref = supervisedQ(cp, Q, y)
                for fixed in (False, True):
                    for stream in (False, True):
                        with self.subTest(K=K, fixed=fixed, stream=stream):
                            p, q = P.copy(), Q.copy()
                            D = (
                                gpu._likelihoodStreamedBackend(
                                    cp,
                                    np,
                                    G,
                                    p,
                                    q,
                                    max_bytes=7 * G["data"][0].nbytes,
                                    prefetch=False,
                                    exact=True,
                                    fixed=fixed,
                                )
                                if stream
                                else gpu._likelihoodResidentBackend(cp, np, G, p, q, fixed=fixed)
                            )
                            gpu._prepareOptimizer(D, y, fixed)
                            score, seen, initial = D["likelihood"], [], []

                            def check(D, p, q):
                                np.testing.assert_array_equal(q.get()[y > 0], ref[y > 0])
                                L = score(D, p, q)
                                seen.append(L)
                                return L

                            def save(p, q, L, n):
                                if n == 0:
                                    np.testing.assert_array_equal(q, ref)
                                    initial.append(L)

                            D["likelihood"] = check
                            run = {"iter": 1, "tole": 0.0, "check": 10, "quiet": True, "save": save}
                            with patch.object(gpu, "_selectBackend", return_value=D):
                                res = gpu.likelihoodRun(
                                    G,
                                    p,
                                    q,
                                    np.full(q.shape[0], 2.0 * p.shape[0]),
                                    y,
                                    run,
                                    fixed=fixed,
                                )
                            self.assertTrue(seen and len(initial) == 1)
                            self.assertAlmostEqual(
                                initial[0], kernels.loglikeMissing(G, P, ref), delta=2e-8
                            )
                            self.assertAlmostEqual(
                                res["like"], kernels.loglikeMissing(G, p, q), delta=2e-8
                            )
                            np.testing.assert_array_equal(q[y > 0], ref[y > 0])
                            if fixed:
                                np.testing.assert_array_equal(p, P)
                            assertValid(p, q)
                            del D
                            gpu._releaseCuda(cp)

    def test_cpu_em_rescue_restores_both_candidates_before_cuda_scores(self):
        with cudaSession() as cp:
            for K in (8, 128):
                g, gl, P, Q, y = self._fixture(K)
                ref = supervisedQ(cp, Q, y)
                for likelihood in (False, True):
                    G = gl if likelihood else packGenotypes(g)
                    for fixed in (False, True):
                        with self.subTest(K=K, gl=likelihood, fixed=fixed):
                            build = (
                                gpu._likelihoodResidentBackend
                                if likelihood
                                else gpu._residentBackend
                            )
                            D = build(cp, np, G, P, ref, fixed=fixed)
                            gpu._prepareOptimizer(D, y, fixed)
                            p, q = D["P"], D["Q"]
                            p1, p2, q1, q2 = (D[x] for x in ("p1", "p2", "q1", "q2"))
                            pr, qr = P.copy(), ref.copy()
                            a, b = (None, None) if fixed else (np.empty_like(P), np.empty_like(P))
                            c, d = np.empty_like(Q), np.empty_like(Q)
                            functions.quasi(G, pr, qr, np.zeros_like(Q), a, b, c, d, y)
                            qr, d = supervisedQ(cp, qr, y), supervisedQ(cp, d, y)
                            if fixed:
                                bad = ref.copy()
                                functions.quasi(
                                    G,
                                    P,
                                    bad,
                                    np.zeros_like(Q),
                                    None,
                                    None,
                                    np.empty_like(Q),
                                    np.empty_like(Q),
                                )
                                self.assertGreater(np.max(np.abs(bad[y == 0] - qr[y == 0])), 1e-8)
                            want = ((P if fixed else pr, qr), (P if fixed else b, d))
                            score, seen = D["likelihood"], []
                            L = score(D, p, q)

                            def check(D, p, q):
                                a0, b0 = want[len(seen)]
                                ph, qh = p.get(), q.get()
                                np.testing.assert_array_equal(qh[y > 0], ref[y > 0])
                                np.testing.assert_allclose(
                                    qh[y == 0], b0[y == 0], atol=2e-15, rtol=2e-14
                                )
                                np.testing.assert_allclose(ph, a0, atol=2e-15, rtol=2e-14)
                                out = score(D, p, q)
                                self.assertAlmostEqual(
                                    out, kernels.loglikeMissing(G, a0, b0), delta=2e-8
                                )
                                seen.append(out)
                                return out

                            D["likelihood"] = check
                            out = gpu._cpuEmProposal(
                                D, G, P, p, q, p1, p2, q1, q2, L, y, fixed, float("inf")
                            )
                            self.assertEqual(len(seen), 2)
                            first = kernels.scoreImproves(seen[0], L) and seen[0] >= seen[1]
                            self.assertEqual(out, (seen[0] if first else seen[1], first))
                            np.testing.assert_array_equal(p.get(), P)
                            np.testing.assert_array_equal(q.get(), ref)
                            assertValid(P if fixed else p1.get(), q1.get())
                            assertValid(P if fixed else p2.get(), q2.get())
                            del D, p, q, p1, p2, q1, q2
                            gpu._releaseCuda(cp)


### Check adaptive CUDA likelihood convergence, resume precision, and exact safeguards
class GlConvergenceCudaTest(unittest.TestCase):
    def test_boundary_fixed_p_fit_preserves_scores_and_final_em_stationarity(self):
        with cudaSession() as cp:
            G, p, q = makeGlFixture(M=73, N=11)
            p[0], p[1] = 1e-5, 1.0 - 1e-5
            G["data"][0], G["data"][1] = [0, 0, 1], [1, 0, 0]
            G["data"][2] = [0.49, 0.02, 0.49]
            G["data"][3] = [0.3333334, 0.3333332, 0.3333334]
            G["data"][4], G["data"][:, -1] = np.float32(1 / 3), np.float32(1 / 3)
            p0, raw = p.copy(), G["data"].copy()
            proposal, phases, scores = gpu._sqpProposal, [], []

            def step(*args, **kwargs):
                phases.append(args[10])
                return proposal(*args, **kwargs)

            def save(p, q, L, it):
                np.testing.assert_array_equal(p, p0)
                np.testing.assert_allclose(
                    L, kernels.loglikeMissing(G, p, q), atol=1e-7, rtol=1e-12
                )
                assertValid(p, q)
                self.assertGreaterEqual(q.min(), 1e-5 / q.shape[1] - 1e-13)
                scores.append(L)

            nrm = np.full(q.shape[0], 2.0 * p.shape[0])
            run = {"iter": 1_000, "tole": 1e-9, "check": 100, "quiet": True, "save": save}
            with (
                patch.object(gpu, "_sqpProposal", side_effect=step),
                patch.object(defaults, "CHECKPOINT_INTERVAL", 1),
            ):
                res = gpu.likelihoodRun(G, p, q, nrm, None, run, fixed=True)
            self.assertIn(res["status"], ("converged", "stalled optimization"))
            self.assertTrue(phases[0])
            self.assertGreaterEqual(len(phases), defaults.LIKELIHOOD_CONVERGENCE_WINDOW + 1)
            self.assertTrue(all(not x for x in phases[-defaults.LIKELIHOOD_CONVERGENCE_WINDOW :]))
            self.assertTrue(all(b >= a - 1e-7 for a, b in zip(scores, scores[1:])))
            np.testing.assert_array_equal(G["data"], raw)

            d = gpu._likelihoodResidentBackend(cp, np, G, p, q, fixed=True)
            qo = cp.empty_like(d["Q"])
            d["map_q"](d, d["P"], d["Q"], qo)
            L = d["likelihood"](d, d["P"], qo)
            self.assertLessEqual(
                L - res["like"], run["tole"] * kernels.stoppingCount(G, nrm) + 1e-7
            )

    def test_actual_fits_preserve_modes_masks_and_resume_precision(self):
        with cudaSession() as cp:
            select, proposal = gpu._selectBackend, gpu._sqpProposal
            for K, stream, off, mode, fold in (
                (3, False, 0, "joint", False),
                (3, False, 0, "fixed", True),
                (3, False, 0, "supervised", True),
                (3, False, 5, "supervised", False),
                (3, True, 0, "joint", True),
                (3, True, 0, "fixed", False),
                (4, False, 0, "joint", False),
                (5, False, 0, "joint", False),
                (5, False, 5, "supervised", False),
                (5, True, 0, "joint", True),
                (16, False, 0, "fixed", True),
                (17, False, 0, "joint", False),
                (17, False, 5, "supervised", False),
                (17, True, 0, "fixed", True),
            ):
                with self.subTest(K=K, stream=stream, off=off, mode=mode, fold=fold):
                    G, p, q = makeGlFixture(K)
                    G = kernels.foldView(G, 1, 3, 953) if fold else G
                    fixed, y = mode == "fixed", None
                    if mode == "supervised":
                        y = np.zeros(q.shape[0], np.uint8)
                        y[:K] = np.arange(1, K + 1)
                        q = supervisedQ(cp, q, y)
                    p0, q0, raw = p.copy(), q.copy(), G["data"].copy()
                    phases, scores = [], []

                    def backend(cp, np, G, P, Q, run, gl=False, fixed=False, y=None):
                        if not stream:
                            return select(cp, np, G, P, Q, run, gl=gl, fixed=fixed, y=y)
                        d = gpu._likelihoodStreamedBackend(
                            cp,
                            np,
                            G,
                            P,
                            Q,
                            max_bytes=11 * G["data"][0].nbytes,
                            prefetch=False,
                            exact=True,
                            fixed=fixed,
                            mixed=not off,
                        )
                        return gpu._prepareOptimizer(d, y, fixed)

                    def step(*args, **kwargs):
                        phases.append(args[10])
                        return proposal(*args, **kwargs)

                    def save(p, q, L, it):
                        exact = kernels.loglikeMissing(G, p, q)
                        np.testing.assert_allclose(L, exact, atol=1e-7, rtol=1e-12)
                        assertValid(p, q)
                        if fixed:
                            np.testing.assert_array_equal(p, p0)
                        if y is not None:
                            np.testing.assert_array_equal(q[y > 0], q0[y > 0])
                        scores.append(exact)

                    run = {
                        "iter": 14,
                        "off": off,
                        "tole": 0.0,
                        "check": 100,
                        "quiet": True,
                        "save": save,
                    }
                    with (
                        patch.object(gpu, "_selectBackend", side_effect=backend),
                        patch.object(gpu, "_sqpProposal", side_effect=step),
                        patch.object(defaults, "CHECKPOINT_INTERVAL", 1),
                    ):
                        res = gpu.likelihoodRun(
                            G, p, q, np.full(q.shape[0], 2.0 * p.shape[0]), y, run, fixed=fixed
                        )
                    self.assertEqual(any(phases), not off)
                    self.assertTrue(any(not v for v in phases))
                    self.assertTrue(all(b >= a - 1e-7 for a, b in zip(scores, scores[1:])))
                    self.assertNotEqual(res["status"], "numerical failure")
                    np.testing.assert_array_equal(G["data"], raw)

    def test_rejected_mixed_candidate_retries_exact_before_em(self):
        with cudaSession():
            G, p, q = makeGlFixture()
            proposal, em = gpu._sqpProposal, gpu._emProposal
            seen = []

            def step(*args, **kwargs):
                if seen and seen[-1][0] == "em":
                    self.assertEqual((args[8]["n"], args[8]["i"]), (0, 0))
                mixed = args[10]
                seen.append(("sqp", mixed))
                out = proposal(*args, **kwargs)
                return (float("-inf"), False) if len(seen) <= 2 else out

            def rescue(*args, **kwargs):
                seen.append(("em", False))
                args[0]["Z"]["n"], args[0]["Z"]["i"] = 3, 2
                return em(*args, **kwargs)

            run = {"iter": 5, "tole": 0.0, "check": 100, "quiet": True}
            with (
                patch.object(gpu, "_sqpProposal", side_effect=step),
                patch.object(gpu, "_emProposal", side_effect=rescue),
            ):
                res = gpu.likelihoodRun(G, p, q, np.full(q.shape[0], 2.0 * p.shape[0]), None, run)
            self.assertEqual(seen[:3], [("sqp", True), ("sqp", False), ("em", False)])
            self.assertTrue(all(not mixed for _, mixed in seen[1:]))
            self.assertTrue(np.isfinite(res["like"]))
            np.testing.assert_allclose(res["like"], kernels.loglikeMissing(G, p, q), atol=1e-7)

    def test_small_gain_requires_an_exact_window_and_independent_em(self):
        with cudaSession() as cp:
            select, proposal = gpu._selectBackend, gpu._sqpProposal
            for K, fixed, stream in (
                (K, fixed, stream)
                for K in (3, 5, 17)
                for fixed in (False, True)
                for stream in (False, True)
            ):
                G, p, q = makeGlFixture(K)
                phases, checks = [], []

                def backend(*args, **kwargs):
                    if stream:
                        d = gpu._likelihoodStreamedBackend(
                            cp,
                            np,
                            G,
                            p,
                            q,
                            max_bytes=11 * G["data"][0].nbytes,
                            prefetch=False,
                            exact=True,
                            fixed=fixed,
                            mixed=True,
                        )
                        d = gpu._prepareOptimizer(d, None, fixed)
                    else:
                        d = select(*args, **kwargs)
                    key = "map_q" if fixed else "map"
                    em = d[key]

                    def check(*a, **kw):
                        if len(phases) == 1 + defaults.LIKELIHOOD_CONVERGENCE_WINDOW:
                            checks.append(len(a))
                        return em(*a, **kw)

                    d[key] = check
                    return d

                def step(*args, **kwargs):
                    phases.append(args[10])
                    return proposal(*args, **kwargs)

                run = {"iter": 20, "tole": 1e6, "check": 100, "quiet": True}
                with (
                    patch.object(gpu, "_selectBackend", side_effect=backend),
                    patch.object(gpu, "_sqpProposal", side_effect=step),
                ):
                    res = gpu.likelihoodRun(
                        G, p, q, np.full(q.shape[0], 2.0 * p.shape[0]), None, run, fixed=fixed
                    )
                self.assertEqual(phases, [True] + [False] * defaults.LIKELIHOOD_CONVERGENCE_WINDOW)
                self.assertTrue(res["conv"] and checks)
                self.assertTrue(all(v == (4 if fixed else 5) for v in checks))


if __name__ == "__main__":
    unittest.main()
