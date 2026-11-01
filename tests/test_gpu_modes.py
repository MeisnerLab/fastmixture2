"""Check CUDA precision and accepted states across analysis modes."""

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
from helpers import assertValid, loadCupy, packGenotypes, writeBeagle, writePlink

from fastmixture2 import defaults, functions, gpu, kernels, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Build called and likelihood panels with missing observations
def fixture(K, M=79, N=47):
    rng = np.random.default_rng(928)
    p, q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
    p[0], p[1] = 1e-5, 1.0 - 1e-5
    x = rng.binomial(2, p @ q.T).astype(np.uint8)
    x[::11, ::7] = 9
    L = np.full((M, N, 3), 0.01, np.float32)
    for a in range(3):
        L[..., a][x == a] = 0.98
    L[x == 9] = np.float32(1 / 3)
    return x, kernels.likelihoodData(L), p, q


### Form canonical supervised rows with the actual CUDA helper
def supervisedQ(cp, q, y):
    d = {"cp": cp, "np": np, "K": q.shape[1]}
    gpu._prepareSupervision(d, y)
    out = cp.asarray(q)
    gpu._superQ(d, out)
    return out.get()


class GpuModesTest(unittest.TestCase):
    def test_cli_random_starts_match_on_cpu_and_cuda(self):
        cp = loadCupy()
        parser, fit = buildParser(), functions.hybridRun
        x, gl, _, _ = fixture(4)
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
                            self.assertEqual(p.dtype, np.float64)
                            self.assertEqual(q.dtype, np.float64)
                            self.assertEqual(run["gpu"], cuda)
                            starts.append((p.copy(), q.copy()))
                            before = kernels.loglikeMissing(G, p, q)
                            res = fit(G, p, q, nr, y, run, fixed=fixed)
                            assertValid(p, q)
                            self.assertTrue(np.isfinite(res["like"]))
                            self.assertGreaterEqual(res["like"], before - 1e-7)
                            np.testing.assert_allclose(
                                res["like"], kernels.loglikeMissing(G, p, q), atol=1e-7, rtol=2e-13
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
        gpu._releaseCuda(cp)

    def test_full_fits_preserve_precision_and_constraints_across_modes(self):
        cp = loadCupy()
        select, sqp, em = gpu._selectBackend, gpu._sqpProposal, gpu._gpuEmProposal
        for K, M, N in (
            (1, 79, 47),
            (3, 79, 47),
            (4, 79, 47),
            (8, 257, 263),
            (16, 769, 773),
            (17, 79, 47),
        ):
            x, gl, p0, q0 = fixture(K, M, N)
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
                                phases.append(args[10])
                                return sqp(*args, **kwargs)

                            def candidate(*args, **kwargs):
                                phases.append(False)
                                return em(*args, **kwargs)

                            def save(p, q, L, it):
                                exact = kernels.loglikeMissing(G, p, q)
                                np.testing.assert_allclose(L, exact, atol=1e-7, rtol=2e-13)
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
                            self.assertFalse(any(s.startswith("CUDA streaming:") for s in runtime))
                            self.assertEqual(backends[0][0], "streamed" if stream else "resident")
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
                                states[-1][1], res["like"], atol=1e-7, rtol=2e-13
                            )
                            self.assertLessEqual(res["iter"], run["iter"])
                            self.assertNotEqual(res["status"], "numerical failure")
                            self.assertTrue(any(not x for x in phases))
                            self.assertTrue(any(phases))
                            np.testing.assert_array_equal(G["data"], raw)
        gpu._releaseCuda(cp)

    def test_cross_validation_scores_actual_cuda_fold_fits(self):
        cp = loadCupy()
        x, gl, p, q = fixture(4)
        fit = functions.hybridRun
        for G in (packGenotypes(x), gl):
            with self.subTest(gl=kernels.isLikelihood(G)):
                p0, q0, seen = p.copy(), q.copy(), []
                nrm = (
                    np.full(q.shape[0], 2.0 * p.shape[0])
                    if kernels.isLikelihood(G)
                    else 2.0 * np.sum(x != 9, axis=0)
                )

                def refit(X, p, q, nrm, y, run, fixed=False):
                    self.assertFalse(run["host_fold_nrm"])
                    res = fit(X, p, q, nrm, y, run, fixed=fixed)
                    np.testing.assert_allclose(
                        res["like"], kernels.loglikeMissing(X, p, q), atol=1e-7, rtol=2e-13
                    )
                    dev, count = kernels.devianceFold(
                        G, p, q, X["fold"], X["folds"], X["fold_seed"]
                    )
                    np.testing.assert_allclose(res["cv_dev"], dev, atol=1e-7, rtol=2e-13)
                    self.assertEqual(res["cv_count"], count)
                    assertValid(p, q)
                    seen.append(X["fold"])
                    return res

                run = {"cv": 2, "iter": 14, "tole": 0.0, "check": 100, "quiet": True, "gpu": True}
                with (
                    patch.object(functions, "hybridRun", side_effect=refit),
                    redirect_stdout(StringIO()),
                ):
                    res = app.cvRun(G, p, q, nrm, 4, np.random.default_rng(930), run)
                self.assertEqual(seen, [0, 1])
                self.assertEqual(len(res["folds"]), 2)
                self.assertTrue(np.isfinite(res["avg"]) and np.isfinite(res["std"]))
                np.testing.assert_array_equal(p, p0)
                np.testing.assert_array_equal(q, q0)
        gpu._releaseCuda(cp)

    def test_cli_initializes_supervised_and_projection_cuda_modes(self):
        cp = loadCupy()
        x, gl, p, q = fixture(4)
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
                        self.assertTrue(np.all(np.isfinite(qo)) and np.all((qo >= 0) & (qo <= 1)))
                        np.testing.assert_allclose(qo.sum(axis=1), 1.0, atol=3e-6, rtol=0)
                        self.assertEqual(pth.exists(), mode == "supervised")
                        with np.load(ckpt, allow_pickle=False) as saved:
                            self.assertEqual("P" in saved.files, mode == "supervised")
                            self.assertLessEqual(int(saved["iteration"]), 14)
                            self.assertTrue(np.isfinite(float(saved["likelihood"])))
                            if mode == "supervised":
                                np.testing.assert_array_equal(saved["Q"][y > 0], qr[y > 0])
                                assertValid(saved["P"], saved["Q"])
        gpu._releaseCuda(cp)


if __name__ == "__main__":
    unittest.main()
