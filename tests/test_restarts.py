"""Check optional Q-permutation restarts and full-data selection."""

__author__ = "Jonas Meisner"

import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import (
    assertValid,
    loadCupy,
    makeEmFixture,
    makeLikelihoodFixture,
    packGenotypes,
    writeBeagle,
    writePlink,
)

from fastmixture2 import defaults, functions, gpu, kernels, shared, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Build isolated fit controls and observed-entry counts
def _controls(G, cuda=False, it=3):
    M, N = kernels.genotypeShape(G)
    nrm = np.full(N, 2.0 * M)
    if not kernels.isLikelihood(G):
        shared.countPackedRows(G["data"], nrm, N)
    run = {"iter": it, "tole": 1e-10, "check": 1, "quiet": True, "gpu": cuda}
    return nrm, run


### Check saved estimates and checkpoints through the real CLI
def _checkCli(test, cuda):
    parser = buildParser()
    for gl in (False, True):
        with test.subTest(gl=gl), tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            x, g, _, _ = makeLikelihoodFixture(M=57, N=19, K=3)
            src = root / "panel.gz"
            if gl:
                writeBeagle(src, g["data"])
                inp = ["--beagle", str(src)]
            else:
                x[::7, ::5] = 9
                parts = [root / f"chr{i}" for i in range(3)]
                for p, a in zip(parts, np.array_split(x, 3)):
                    writePlink(p, a)
                inp = ["--bfile", *map(str, parts)]
            args = inp + [
                "--K",
                "3",
                "--iter",
                "3",
                "--seed",
                "31",
                "--random-init",
                "--threads",
                os.environ.get("OMP_NUM_THREADS", "1"),
            ]
            if cuda:
                args.append("--gpu")
            ckpt = root / "fit.npz"
            with redirect_stdout(StringIO()):
                app.main(parser.parse_args(args + ["--out", str(root / "base")]))
                app.main(
                    parser.parse_args(
                        args
                        + ["--out", str(root / "fit"), "--restarts", "2", "--checkpoint", str(ckpt)]
                    )
                )
            base = (root / "base.K3.s31.log").read_text()
            log = (root / "fit.K3.s31.log").read_text()
            l0 = float(base.split("Final log-likelihood: ")[-1].splitlines()[0])
            with np.load(ckpt, allow_pickle=False) as dat:
                p0, q0 = dat["P"].copy(), dat["Q"].copy()
                test.assertGreaterEqual(float(dat["likelihood"]), l0)
                test.assertEqual(
                    float(dat["likelihood"]),
                    float(log.split("Final log-likelihood: ")[-1].splitlines()[0]),
                )
            np.testing.assert_allclose(np.loadtxt(root / "fit.K3.s31.P"), p0, atol=5.1e-11, rtol=0)
            np.testing.assert_allclose(np.loadtxt(root / "fit.K3.s31.Q"), q0, atol=5.1e-11, rtol=0)
            test.assertIn("Restart 2/2:", log)
            test.assertIn("Restart selection:", log)
            test.assertIn("Restarts: 2 | best-fit Q permutations", log)

            with (
                patch.object(utils, "initializeRandom", side_effect=AssertionError("Initialized")),
                redirect_stdout(StringIO()),
            ):
                app.main(
                    parser.parse_args(
                        args
                        + ["--out", str(root / "resume"), "--restarts", "1", "--resume", str(ckpt)]
                    )
                )
            with np.load(ckpt, allow_pickle=False) as dat:
                test.assertGreaterEqual(float(dat["likelihood"]), l0)
            test.assertIn("Restart 1/1:", (root / "resume.K3.s31.log").read_text())


### Check selection, isolation and actual CPU refits
class RestartTest(unittest.TestCase):
    def test_cli_defaults_and_invalid_modes(self):
        parser = buildParser()
        args = ["--bfile", "absent", "--K", "3"]
        self.assertEqual(parser.parse_args(args).restarts, 0)
        for opt, msg in (
            (["--restarts", "-1"], "non-negative"),
            (["--restarts", "1", "--supervised", "absent"], "unsupervised mode"),
            (["--restarts", "1", "--projection", "absent"], "unsupervised mode"),
        ):
            with self.subTest(opt=opt), self.assertRaisesRegex(ValueError, msg):
                app._validateArgs(parser.parse_args(args + opt))

    def test_disabled_and_single_component_restarts_do_no_work(self):
        for n, k, it, like in (
            (0, 3, 3, -1.0),
            (2, 1, 3, -1.0),
            (2, 3, 0, -1.0),
            (2, 3, 3, np.nan),
        ):
            g, p, q, rng = makeEmFixture("packed", 29, 13, k)
            nrm, run = _controls(g, it=it)
            res = {"like": like, "elapsed": 0.0}
            p0, q0, state = p.copy(), q.copy(), rng.bit_generator.state
            with (
                self.subTest(n=n, K=k, it=it, like=like),
                patch.object(utils, "_subsetData", side_effect=AssertionError("Gathered")),
                patch.object(kernels, "estimateFreq", side_effect=AssertionError("Scanned")),
                patch.object(functions, "hybridRun", side_effect=AssertionError("Fitted")),
            ):
                self.assertIs(functions.restartRun(g, p, q, nrm, rng, run, res, n), res)
            np.testing.assert_array_equal(p, p0)
            np.testing.assert_array_equal(q, q0)
            self.assertEqual(rng.bit_generator.state, state)

    def _checkParents(self, kind, cuda, m):
        M, N, K = 31, 13, 3
        g, p, q, rng = makeEmFixture(kind, M, N, K)
        p0, q0 = p.copy(), q.copy()
        nrm, run = _controls(g, cuda=cuda)
        messages, saved, subsets = [], [], []
        run.update(L0=1e99, off=100, log=messages.append)
        scores = [-10.0, -30.0, -5.0, np.nan]
        want, calls = [], [0] * 4
        draw = np.random.default_rng()
        draw.bit_generator.state = rng.bit_generator.state
        lo = np.arange(m) * M // m
        hi = (np.arange(m) + 1) * M // m
        plans = []
        for _ in scores:
            s = draw.integers(lo, hi).astype(np.uint32)
            j = draw.permutation(K)
            if np.all(j == np.arange(K)):
                j = np.roll(j, 1)
            plans.append((s, j))

        def save(a, b, L, it):
            saved.append((a.copy(), b.copy(), L, it))

        def fit(X, a, b, nr, y, opt, **kw):
            self.assertNotIn("L0", opt)
            self.assertNotIn("off", opt)
            self.assertNotIn("save", opt)
            self.assertNotIn("log", opt)
            self.assertIsNone(y)
            self.assertEqual(opt["gpu"], cuda)
            np.testing.assert_array_equal(p, p0)
            np.testing.assert_array_equal(q, q0)
            i = len(want)
            src = (p0, q0) if i == 0 else want[0] if i < 3 else want[2]
            s, j = plans[i]
            if m < M and a.shape[0] == m:
                np.testing.assert_array_equal(a, src[0][s])
                np.testing.assert_array_equal(b, src[1][:, j])
                np.testing.assert_array_equal(X["data"], g["data"][s])
                self.assertTrue(np.all((s >= lo) & (s < hi)))
                subsets.append(s)
                a.fill(0.4 + i / 20)
                L = 1e6 - i
            else:
                self.assertEqual(calls[i], 0)
                if m < M:
                    np.testing.assert_array_equal(s, subsets[-1])
                    mask = np.ones(M, dtype=bool)
                    mask[s] = False
                    np.testing.assert_array_equal(a[s], np.full((m, K), 0.4 + i / 20))
                    np.testing.assert_array_equal(a[mask], np.full((M - m, K), 0.25))
                else:
                    np.testing.assert_array_equal(X["data"], g["data"])
                    np.testing.assert_array_equal(a, src[0][s])
                np.testing.assert_array_equal(b, src[1][:, j])
                a.fill(0.3 + i / 20)
                b[:] = (0.2 + i / 20, 0.3, 0.5 - i / 20)
                L = scores[i]
                want.append((a.copy(), b.copy()))
                calls[i] += 1
            return {
                "like": L,
                "iter": i + 1,
                "elapsed": 0.0,
                "conv": False,
                "status": "iteration limit",
            }

        run["save"] = save
        res = {
            "like": -20.0,
            "iter": 100,
            "elapsed": 0.0,
            "status": "stalled optimization",
            "conv": False,
        }
        with (
            patch.object(defaults, "INITIALIZATION_MARKERS", m),
            patch.object(functions, "hybridRun", side_effect=fit),
            patch.object(utils, "_projectP", side_effect=lambda *a: np.full((M, K), 0.25)) as cpu,
            patch.object(gpu, "projectP", side_effect=lambda *a: np.full((M, K), 0.25)) as device,
        ):
            out = functions.restartRun(g, p, q, nrm, rng, run, res, 4)
        self.assertEqual(cpu.call_count, 4 if m < M and not cuda else 0)
        self.assertEqual(device.call_count, 4 if m < M and cuda else 0)
        self.assertEqual(out["like"], -5.0)
        self.assertEqual(out["iter"], 3)
        self.assertEqual(out["status"], "iteration limit")
        np.testing.assert_array_equal(p, want[2][0])
        np.testing.assert_array_equal(q, want[2][1])
        self.assertEqual([a[2] for a in saved], [-10.0, -5.0])
        for a, b, L, _ in saved:
            i = 0 if L == -10.0 else 2
            np.testing.assert_array_equal(a, want[i][0])
            np.testing.assert_array_equal(b, want[i][1])
        if m < M:
            self.assertTrue(any(not np.array_equal(subsets[0], s) for s in subsets[1:]))
        self.assertEqual(calls, [1, 1, 1, 1])
        self.assertEqual(messages[-1].split(" | ")[0], "Restart selection: restart 3")

    def test_subsets_use_the_best_full_data_parent_and_restore_rows(self):
        for kind in ("packed", "likelihood"):
            for cuda in (False, True):
                with self.subTest(kind=kind, cuda=cuda):
                    self._checkParents(kind, cuda, 9)

    def test_small_panels_use_the_best_parent_without_subset_projection(self):
        for kind in ("packed", "likelihood"):
            for cuda in (False, True):
                with self.subTest(kind=kind, cuda=cuda):
                    self._checkParents(kind, cuda, 31)

    def test_small_panels_use_all_markers_without_copying_or_projection(self):
        g, p, q, rng = makeEmFixture("packed", 29, 13, 2)
        nrm, run = _controls(g)
        p0, q0 = p.copy(), q.copy()
        res = {"like": 0.0, "iter": 3, "elapsed": 0.0}

        def fit(X, a, b, nr, y, opt):
            np.testing.assert_array_equal(X["data"], g["data"])
            np.testing.assert_array_equal(a, p0)
            np.testing.assert_array_equal(b, q0[:, ::-1])
            a.fill(0.1)
            return {"like": -1.0, "iter": 1, "elapsed": 0.0, "status": "converged"}

        with (
            patch.object(functions, "hybridRun", side_effect=fit) as stage,
            patch.object(utils, "_projectP", side_effect=AssertionError("Projected")),
            patch.object(utils, "_subsetData", side_effect=AssertionError("Copied full input")),
            patch.object(kernels, "estimateFreq", side_effect=AssertionError("Scanned")),
        ):
            out = functions.restartRun(g, p, q, nrm, rng, run, res, 3)
        self.assertEqual(stage.call_count, 3)
        self.assertEqual(out["like"], res["like"])
        np.testing.assert_array_equal(p, p0)
        np.testing.assert_array_equal(q, q0)

    def test_subset_without_observations_keeps_the_original(self):
        M, m = 29, 5
        seed = 394
        r = np.random.default_rng(seed)
        s = r.integers(np.arange(m) * M // m, (np.arange(m) + 1) * M // m)
        x = np.ones((M, 3), dtype=np.uint8)
        x[s, 0] = 9
        g = packGenotypes(x)
        p, q = np.full((M, 2), 0.4), np.full((3, 2), 0.5)
        nrm, run = _controls(g)
        messages = []
        run["log"] = messages.append
        res = {"like": -1.0, "iter": 3, "elapsed": 0.0}
        with (
            patch.object(defaults, "INITIALIZATION_MARKERS", m),
            patch.object(functions, "hybridRun", side_effect=AssertionError("Fitted")),
        ):
            out = functions.restartRun(g, p, q, nrm, np.random.default_rng(seed), run, res, 1)
        self.assertEqual(out["like"], res["like"])
        self.assertIn("skipped", messages[0])
        np.testing.assert_array_equal(p, np.full((M, 2), 0.4))

    def test_native_cpu_refits_are_reproducible_with_mapped_subsets(self):
        for kind in ("packed", "likelihood"):
            g, p, q, _ = makeEmFixture(kind, 137, 31, 3)
            nrm, run = _controls(g, it=4)
            res = functions.hybridRun(g, p, q, nrm, None, run)
            p0, q0 = p.copy(), q.copy()
            seen = []
            fit = functions.hybridRun

            def inspect(X, *a, **kw):
                if X["data"].shape[0] == 53:
                    seen.append(kernels.isMemoryMapped(X))
                return fit(X, *a, **kw)

            with (
                self.subTest(kind=kind),
                patch.object(defaults, "INITIALIZATION_MARKERS", 53),
                patch.object(defaults, "SVD_WORKSPACE_BYTES", 256),
                patch.object(functions, "hybridRun", side_effect=inspect),
            ):
                out = functions.restartRun(g, p, q, nrm, np.random.default_rng(391), run, res, 2)
                p1, q1 = p0.copy(), q0.copy()
                out1 = functions.restartRun(g, p1, q1, nrm, np.random.default_rng(391), run, res, 2)
            self.assertEqual(seen, [True] * 4)
            self.assertGreaterEqual(out["like"], res["like"])
            self.assertEqual(out["like"], out1["like"])
            np.testing.assert_array_equal(p, p1)
            np.testing.assert_array_equal(q, q1)
            self.assertAlmostEqual(out["like"], kernels.loglikeMissing(g, p, q), delta=1e-8)
            assertValid(p, q)

    def test_cli_multifile_likelihood_checkpoint_and_resume(self):
        _checkCli(self, False)


### Exercise the same restart driver with actual resident and streamed CUDA kernels
class CudaRestartTest(unittest.TestCase):
    def setUp(self):
        self.cp = loadCupy()

    def test_cuda_subset_projection_and_full_data_selection(self):
        for kind in ("packed", "likelihood"):
            for streamed in (False, True):
                g, p, q, _ = makeEmFixture(kind, 137, 259, 5)
                nrm, run = _controls(g, cuda=True)
                select = gpu._selectBackend

                def backend(cp, np, X, p, q, opt, gl=False, fixed=False, y=None):
                    if not streamed:
                        D = select(cp, np, X, p, q, opt, gl=gl, fixed=fixed, y=y)
                    else:
                        build = gpu._likelihoodStreamedBackend if gl else gpu._streamedBackend
                        D = build(
                            cp,
                            np,
                            X,
                            p,
                            q,
                            max_bytes=11 * X["data"][0].nbytes,
                            prefetch=False,
                            exact=True,
                            fixed=fixed,
                            mixed=opt["iter"] > defaults.GPU_SQP_EXACT_POLISH_ITERATIONS,
                        )
                        D = gpu._prepareOptimizer(D, y, fixed)
                    self.assertEqual(D["mode"], "streamed" if streamed else "resident")
                    return D

                with (
                    self.subTest(kind=kind, streamed=streamed),
                    patch.object(defaults, "INITIALIZATION_MARKERS", 53),
                    patch.object(gpu, "_selectBackend", side_effect=backend),
                    patch.object(utils, "_projectP", side_effect=AssertionError("CPU projected")),
                    patch.object(gpu, "projectP", wraps=gpu.projectP) as project,
                    patch.object(functions, "hybridRun", wraps=functions.hybridRun) as stage,
                ):
                    res = functions.hybridRun(g, p, q, nrm, None, run)
                    out = functions.restartRun(
                        g, p, q, nrm, np.random.default_rng(391), run, res, 2
                    )
                self.assertEqual(project.call_count, 2)
                self.assertEqual(stage.call_count, 5)
                self.assertGreaterEqual(out["like"], res["like"])
                self.assertAlmostEqual(out["like"], kernels.loglikeMissing(g, p, q), delta=1e-8)
                assertValid(p, q)

    def test_cuda_cli_multifile_likelihood_checkpoint_and_resume(self):
        _checkCli(self, True)


if __name__ == "__main__":
    unittest.main()
