"""Check paired restart rounds, independent parents and full-data selection."""

__author__ = "Jonas Meisner"

import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import (
    _unpack,
    assertValid,
    cudaSession,
    makeEmFixture,
    makeLikelihoodFixture,
    packGenotypes,
    referenceEmMap,
    writeBeagle,
    writePlink,
)

from fastmixture2 import defaults, functions, gpu, kernels, shared, sqp, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Build isolated fit controls and observed-entry counts
def _controls(G, cuda=False, it=3):
    M, N = kernels.genotypeShape(G)
    nrm = np.full(N, 2.0 * M)
    if not kernels.isLikelihood(G):
        shared.countPackedRows(G["data"], nrm, N)
    run = {"iter": it, "tole": 1e-10, "check": 1, "quiet": True, "gpu": cuda, "seed": 31}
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
            console = StringIO()
            with redirect_stdout(console):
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
            test.assertIn("Restarts: 2 rounds | Q permutations 2 | merge/split 2", log)
            for i in (1, 2):
                for name in ("Q permutation", "Merge/split"):
                    test.assertIn(f"Restart {i}/2: {name} |", log)
            lines = [
                s.expandtabs(8) for s in console.getvalue().splitlines() if s.startswith("Restart ")
            ]
            test.assertEqual(len(lines), 2)
            test.assertEqual([s.rfind("(") for s in lines], [48, 48])
            for i, line in enumerate(lines, 1):
                test.assertTrue(line.startswith(f"Restart {i}/2:"))
                test.assertRegex(line, r"\((improved|unchanged)\) +\(\d+\.\ds\)$")
                row = next(s for s in log.splitlines() if f"Restart {i}/2 summary:" in s)
                score, tag, sec = row.split("log-likelihood ", 1)[1].split(" | ")
                test.assertIn(f"{float(score):.6f} ({tag})", line)
                test.assertTrue(line.endswith(f"({float(sec.split()[0]):.1f}s)"))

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
            log = (root / "resume.K3.s31.log").read_text()
            for name in ("Q permutation", "Merge/split"):
                test.assertIn(f"Restart 1/1: {name} |", log)


### Check selection, isolation and actual CPU refits
class RestartTest(unittest.TestCase):
    def test_restarts_keep_scratch_placement_without_initialization_progress(self):
        G, p, q, rng = makeEmFixture("packed", 73, 37, 3)
        res = dict(
            like=kernels.loglikeMissing(G, p, q),
            iter=1,
            conv=False,
            status="iteration limit",
            elapsed=0.0,
        )
        for mode in ("main", "override", "disabled"):
            lines, other = [], []
            run = dict(
                iter=1, tole=1e-10, check=1, quiet=True, scratch="analysis", log=lines.append
            )
            if mode != "main":
                run["scratch_log"] = other.append if mode == "override" else None
            log = run.get("scratch_log", run["log"])
            with (
                self.subTest(mode=mode),
                patch.object(defaults, "INITIALIZATION_MARKERS", 31),
                patch.object(utils, "_refineSubset", return_value=None) as refine,
            ):
                functions.restartRun(G, p, q, np.full(37, 146.0), rng, run, res, 1)
            self.assertEqual(refine.call_count, 2)
            for call in refine.call_args_list:
                self.assertEqual(call.args[4]["scratch"], "analysis")
                self.assertEqual(call.args[4].get("scratch_log"), log)
                self.assertNotIn("log", call.args[4])

    def test_cli_defaults_and_invalid_modes(self):
        parser = buildParser()
        args = ["--bfile", "absent", "--K", "3"]
        self.assertEqual(parser.parse_args(args).restarts, 0)
        self.assertEqual(parser.parse_args(args + ["--restarts", "2"]).restarts, 2)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
            parser.parse_args(args + ["--restart", "1"])
        self.assertEqual(exc.exception.code, 2)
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
        messages, saved, console = [], [], StringIO()
        run.update(L0=1e99, off=100, log=messages.append, quiet=False)
        scores = [-60.0, -80.0, -65.0, -70.0, -55.0, -50.0, -54.0, np.nan]
        parents = [None, None, 0, 1, 0, 3, 4, 5]
        want, refined, mutated = [], {}, {}
        draw = np.random.default_rng()
        draw.bit_generator.state = rng.bit_generator.state
        lo, hi = np.arange(m) * M // m, (np.arange(m) + 1) * M // m
        plans = []
        for i in range(4):
            s = draw.integers(lo, hi).astype(np.uint32)
            j = draw.permutation(K)
            if np.all(j == np.arange(K)):
                j = np.roll(j, 1)
            r = np.random.default_rng(np.random.SeedSequence([run["seed"], K, i + 1, 0x4652]))
            held = np.sort(r.choice(N, N // 2, replace=False))
            free = np.ones(N, dtype=bool)
            free[held] = False
            plans.append((s, j, np.r_[np.flatnonzero(free), held]))

        def source(i):
            return (p0, q0) if parents[i] is None else want[parents[i]]

        def mutate(a, b, r, step):
            i = len(want)
            self.assertEqual(i % 2, 1)
            self.assertEqual(step, i // 2)
            s = plans[step][0]
            src = source(i)
            np.testing.assert_array_equal(a, src[0][s])
            np.testing.assert_array_equal(b, src[1])
            ref = np.random.default_rng(np.random.SeedSequence([run["seed"], K, step + 1, 0x4D53]))
            np.testing.assert_array_equal(r.uniform(size=N), ref.uniform(size=N))
            a.fill(0.2 + i / 100)
            b[:] = (0.2 + i / 100, 0.3, 0.5 - i / 100)
            mutated[i] = a.copy(), b.copy()

        def fit(X, a, b, nr, y, opt, **kw):
            for key in ("L0", "off", "save", "log"):
                self.assertNotIn(key, opt)
            self.assertEqual(opt["gpu"], cuda)
            np.testing.assert_array_equal(p, p0)
            np.testing.assert_array_equal(q, q0)
            i = len(want)
            s, j, order = plans[i // 2]
            if X is not g:
                if i % 2:
                    self.assertIsNone(y)
                    np.testing.assert_array_equal(a, mutated[i][0])
                    np.testing.assert_array_equal(b, mutated[i][1])
                    order = np.arange(N)
                else:
                    src = source(i)
                    np.testing.assert_array_equal(a, src[0][s])
                    np.testing.assert_array_equal(b, src[1][:, j][order])
                    np.testing.assert_array_equal(y, b[N - N // 2 :])
                    self.assertFalse(np.shares_memory(b, y))
                x = X["data"] if kind == "likelihood" else _unpack(X)
                old = g["data"] if kind == "likelihood" else _unpack(g)
                np.testing.assert_array_equal(x, old[s][:, order])
                if kind == "packed":
                    np.testing.assert_array_equal(nr, 2.0 * (x != 9).sum(axis=0))
                self.assertTrue(np.all((s >= lo) & (s < hi)))
                a.fill(0.4 + i / 100)
                stop = N if y is None else N - N // 2
                b[:stop] = (0.1 + i / 100, 0.3, 0.6 - i / 100)
                restored = np.empty_like(b)
                restored[order] = b
                refined[i] = restored
                L = 1e6
            else:
                self.assertIsNone(y)
                if m < M:
                    mask = np.ones(M, dtype=bool)
                    mask[s] = False
                    np.testing.assert_array_equal(a[s], np.full((m, K), 0.4 + i / 100))
                    np.testing.assert_array_equal(a[mask], np.full((M - m, K), 0.25))
                    np.testing.assert_array_equal(b, refined[i])
                elif i % 2:
                    np.testing.assert_array_equal(a, mutated[i][0])
                    np.testing.assert_array_equal(b, mutated[i][1])
                else:
                    np.testing.assert_array_equal(a, np.full((m, K), 0.4 + i / 100))
                    np.testing.assert_array_equal(b, refined[i])
                a.fill(0.3 + i / 100)
                b[:] = (0.2 + i / 100, 0.3, 0.5 - i / 100)
                L = scores[i]
                want.append((a.copy(), b.copy()))
            return {
                "like": L,
                "iter": i + 1,
                "elapsed": 0.0,
                "conv": False,
                "status": "iteration limit",
            }

        run["save"] = lambda a, b, L, it: saved.append((a.copy(), b.copy(), L, it))
        res = {
            "like": -100.0,
            "iter": 100,
            "elapsed": 0.0,
            "status": "stalled optimization",
            "conv": False,
        }
        with (
            patch.object(defaults, "INITIALIZATION_MARKERS", m),
            patch.object(functions, "hybridRun", side_effect=fit),
            patch.object(utils, "_mergeSplit", side_effect=mutate) as mutation,
            patch.object(utils, "_projectP", side_effect=lambda *a: np.full((M, K), 0.25)) as cpu,
            patch.object(gpu, "projectP", side_effect=lambda *a: np.full((M, K), 0.25)) as device,
            patch.object(functions, "time", side_effect=range(100)),
            redirect_stdout(console),
        ):
            out = functions.restartRun(g, p, q, nrm, rng, run, res, 4)
        self.assertEqual(mutation.call_count, 4)
        self.assertEqual(cpu.call_count, 8 if m < M and not cuda else 0)
        self.assertEqual(device.call_count, 8 if m < M and cuda else 0)
        self.assertEqual(out["like"], -50.0)
        self.assertEqual(out["iter"], 6)
        self.assertEqual(out["status"], "iteration limit")
        np.testing.assert_array_equal(p, want[5][0])
        np.testing.assert_array_equal(q, want[5][1])
        self.assertEqual([a[2] for a in saved], [-60.0, -55.0, -50.0])
        for (a, b, _, _), i in zip(saved, (0, 4, 5)):
            np.testing.assert_array_equal(a, want[i][0])
            np.testing.assert_array_equal(b, want[i][1])
        self.assertEqual(len(want), 8)
        self.assertEqual(len(refined), 8 if m < M else 4)
        self.assertEqual(messages[-1].split(" | ")[0], "Restart selection: restart 3 (merge/split)")
        fits = [s for s in messages if " | log-likelihood " in s]
        self.assertEqual(len(fits), 8)
        for i, msg in enumerate(fits):
            name = "merge/split" if i % 2 else "Q permutation"
            self.assertTrue(msg.startswith(f"Restart {i // 2 + 1}/4: {name} |"))
        for i in (1, 3, 6):
            self.assertIn("| kept", fits[i])
        lines = [s for s in console.getvalue().splitlines() if s.startswith("Restart ")]
        self.assertEqual(len(lines), 4)
        for i, (L, tag) in enumerate(
            zip((-60.0, -60.0, -50.0, -50.0), ("improved", "unchanged") * 2), 1
        ):
            self.assertIn(f"{L:.6f} ({tag})", lines[i - 1])
            self.assertIn(
                f"Restart {i}/4 summary: best log-likelihood {L:.17g} | {tag} | 5.0 s", messages
            )
        return console.getvalue(), messages

    def test_restarts_keep_independent_parents_with_and_without_subsets(self):
        for m in (9, 31):
            for kind in ("packed", "likelihood"):
                with self.subTest(m=m, kind=kind):
                    self.assertEqual(
                        self._checkParents(kind, False, m), self._checkParents(kind, True, m)
                    )

    def test_each_round_runs_both_tracks_with_low_component_fallback(self):
        # K=2 refines Q permutations without merge/split, projection, or frequency scans
        g, p, q, rng = makeEmFixture("packed", 29, 13, 2)
        nrm, run = _controls(g)
        p0, q0 = p.copy(), q.copy()
        res = {"like": 0.0, "iter": 3, "elapsed": 0.0}

        def fitK2(X, a, b, nr, y, opt):
            if y is not None:
                np.testing.assert_array_equal(a, p0)
                self.assertEqual(y.shape, (6, 2))
                np.testing.assert_array_equal(y, b[-6:])
                a.fill(0.1)
            else:
                np.testing.assert_array_equal(X["data"], g["data"])
                np.testing.assert_array_equal(a, np.full_like(p0, 0.1))
                np.testing.assert_array_equal(b, q0[:, ::-1])
            return {"like": -1.0, "iter": 1, "elapsed": 0.0, "status": "converged"}

        with (
            patch.object(functions, "hybridRun", side_effect=fitK2) as stage,
            patch.object(utils, "_projectP", side_effect=AssertionError("Projected")),
            patch.object(kernels, "estimateFreq", side_effect=AssertionError("Scanned")),
        ):
            out = functions.restartRun(g, p, q, nrm, rng, run, res, 3)
        self.assertEqual(stage.call_count, 6)
        self.assertEqual(out["like"], res["like"])
        np.testing.assert_array_equal(p, p0)
        np.testing.assert_array_equal(q, q0)

        for K in (1, 2, 3):
            for m in (11, 29):
                for n in (0, 1, 2, 3, 5, 12):
                    g, p, q, rng = makeEmFixture("packed", 29, 13, K)
                    nr, run = _controls(g)
                    calls = []

                    def fit(X, a, b, nrm, y, opt):
                        calls.append((X is g, y is not None))
                        return {"like": -1.0, "iter": 1, "elapsed": 0.0, "status": "converged"}

                    with (
                        self.subTest(K=K, m=m, n=n),
                        patch.object(defaults, "INITIALIZATION_MARKERS", m),
                        patch.object(functions, "hybridRun", side_effect=fit),
                        patch.object(utils, "_mergeSplit", wraps=utils._mergeSplit) as mutate,
                        patch.object(utils, "_projectP", return_value=p.copy()) as project,
                    ):
                        out = functions.restartRun(
                            g, p, q, nr, rng, run, {"like": 0.0, "elapsed": 0.0}, n
                        )
                    perm = n if K > 1 else 0
                    split = n if K >= 3 else 0
                    count = perm + split
                    self.assertEqual(sum(full for full, _ in calls), count)
                    self.assertEqual(sum(frozen for _, frozen in calls), perm)
                    self.assertEqual(
                        [frozen for full, frozen in calls if not full],
                        ([True, False] * n if K >= 3 and m < 29 else [True] * perm),
                    )
                    self.assertEqual(mutate.call_count, split)
                    self.assertEqual(
                        [c.args[-1] for c in mutate.call_args_list], list(range(split))
                    )
                    self.assertEqual(len(calls), count + (count if m < 29 else perm))
                    self.assertEqual(project.call_count, count if m < 29 else 0)
                    self.assertEqual(out["like"], 0.0)

    def test_skipped_subset_attempts_both_tracks_and_keeps_the_original(self):
        M, m, seed = 29, 5, 394
        r = np.random.default_rng(seed)
        s = r.integers(np.arange(m) * M // m, (np.arange(m) + 1) * M // m)
        x = np.ones((M, 3), dtype=np.uint8)
        x[s, 0] = 9
        g = packGenotypes(x)
        p, q = np.full((M, 3), 0.4), np.full((3, 3), 1 / 3)
        nrm, run = _controls(g)
        messages = []
        console = StringIO()
        run.update(log=messages.append, quiet=False)
        res = {"like": -1.0, "iter": 3, "elapsed": 0.0}
        with (
            patch.object(defaults, "INITIALIZATION_MARKERS", m),
            patch.object(functions, "hybridRun", side_effect=AssertionError("Fitted")),
            patch.object(utils, "_projectP", side_effect=AssertionError("Projected")),
            redirect_stdout(console),
        ):
            out = functions.restartRun(g, p, q, nrm, np.random.default_rng(seed), run, res, 1)
        self.assertEqual(out["like"], res["like"])
        self.assertEqual(sum("| skipped (sample" in s for s in messages), 2)
        self.assertTrue(any("summary: best log-likelihood -1 | skipped |" in s for s in messages))
        for name in ("Q permutation", "merge/split"):
            self.assertTrue(any(s.startswith(f"Restart 1/1: {name} | skipped") for s in messages))
        lines = [s for s in console.getvalue().splitlines() if s.startswith("Restart ")]
        self.assertEqual(len(lines), 1)
        self.assertIn("-1.000000 (skipped)", lines[0])
        np.testing.assert_array_equal(p, np.full((M, 3), 0.4))
        np.testing.assert_array_equal(q, np.full((3, 3), 1 / 3))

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
                out = functions.restartRun(g, p, q, nrm, np.random.default_rng(391), run, res, 5)
                p1, q1 = p0.copy(), q0.copy()
                out1 = functions.restartRun(g, p1, q1, nrm, np.random.default_rng(391), run, res, 5)
            self.assertEqual(seen, [True] * 20)
            self.assertGreaterEqual(out["like"], res["like"])
            np.testing.assert_allclose(out["like"], out1["like"], atol=1e-10, rtol=1e-12)
            np.testing.assert_allclose(p, p1, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(q, q1, atol=1e-12, rtol=1e-12)
            self.assertAlmostEqual(out["like"], kernels.loglikeMissing(g, p, q), delta=1e-8)
            assertValid(p, q)

    def test_cli_multifile_likelihood_checkpoint_and_resume(self):
        _checkCli(self, False)


### Check component mutation geometry and boundary cases
class MergeSplitTest(unittest.TestCase):
    def test_merge_and_split_preserve_mass_and_transfer_frequency_contrast(self):
        for K in (3, 5, 9):
            rng = np.random.default_rng(19)
            p0 = rng.uniform(0.3, 0.7, (37, K))
            p0[0] = 1e-5
            p0[1] = 1 - 1e-5
            q0 = rng.dirichlet(np.ones(K), 13)
            pairs = sorted(
                (np.sum((p0[:, u] - p0[:, v]) ** 2), u, v)
                for u in range(K)
                for v in range(u + 1, K)
            )
            for i in range(K + 1):
                p, q = p0.copy(), q0.copy()
                _, u, v = pairs[i % K]
                w = q0.sum(axis=0)
                z = w.copy()
                z[[u, v]] = -1
                c = int(np.argmax(z))
                with self.subTest(K=K, i=i):
                    utils._mergeSplit(p, q, np.random.default_rng(17), i)
                    assertValid(p, q)
                    np.testing.assert_allclose(q.sum(axis=1), q0.sum(axis=1), atol=2e-15, rtol=0)
                    np.testing.assert_allclose(q[:, u], q0[:, u] + q0[:, v], atol=2e-15, rtol=0)
                    np.testing.assert_allclose(q[:, v] + q[:, c], q0[:, c], atol=2e-15, rtol=0)
                    np.testing.assert_allclose(
                        (w[u] + w[v]) * p[:, u],
                        w[u] * p0[:, u] + w[v] * p0[:, v],
                        atol=2e-14,
                        rtol=0,
                    )
                    np.testing.assert_allclose(
                        p[:, c] - p[:, v], p0[:, u] - p0[:, v], atol=2e-15, rtol=0
                    )
                    np.testing.assert_allclose(
                        (p[:, c] + p[:, v]) / 2, p0[:, c], atol=2e-15, rtol=0
                    )
                    idx = [j for j in range(K) if j not in (u, v, c)]
                    np.testing.assert_array_equal(p[:, idx], p0[:, idx])
                    np.testing.assert_array_equal(q[:, idx], q0[:, idx])
                    self.assertTrue(np.all(q[:, v] >= 0.25 * q0[:, c]))
                    self.assertTrue(np.all(q[:, v] <= 0.75 * q0[:, c]))
                    p1, q1 = p0.copy(), q0.copy()
                    utils._mergeSplit(p1, q1, np.random.default_rng(17), i)
                    np.testing.assert_array_equal(p, p1)
                    np.testing.assert_array_equal(q, q1)
                    p1, q1 = p0.copy(), q0.copy()
                    flip = np.arange(len(p1)) % 3 == 0
                    p1[flip] = 1 - p1[flip]
                    utils._mergeSplit(p1, q1, np.random.default_rng(17), i)
                    p1[flip] = 1 - p1[flip]
                    np.testing.assert_allclose(p1, p, atol=4e-15, rtol=0)
                    np.testing.assert_array_equal(q1, q)

    def test_empty_components_boundary_clamping_and_fold_rejection(self):
        for N in (1, 13):
            p = np.full((23, 3), 1 - 1e-5)
            p[:, 2] = 1e-5
            q = np.zeros((N, 3))
            q[:, 2] = 1
            with self.subTest(N=N):
                utils._mergeSplit(p, q, np.random.default_rng(2), 0)
                assertValid(p, q)
                np.testing.assert_array_equal(q[:, 0], 0)
                np.testing.assert_allclose(q.sum(axis=1), 1, atol=2e-15, rtol=0)

        p = np.full((11, 3), 0.5)
        q = np.array([[0.3, 0.7 + np.finfo(float).eps, 0.0], [0.2, 0.2, 0.6]], dtype=np.float64)
        utils._mergeSplit(p, q, np.random.default_rng(1), 0)
        self.assertLessEqual(q.max(), 1.0)
        self.assertGreaterEqual(q.min(), 0.0)
        G = packGenotypes(np.ones((11, 2), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "fold masks"):
            utils._projectP(kernels.foldView(G, 0, 2, 1), np.full(11, 0.5, np.float32), q)


### Check fitted Q anchors independently of restart selection
class FrozenQTest(unittest.TestCase):
    def test_cpu_proposals_preserve_anchors_and_include_all_samples_in_p(self):
        for kind in ("packed", "likelihood"):
            g, p, q, _ = makeEmFixture(kind, 73, 17, 5)
            nr, run = _controls(g, it=4)
            anchor = q[9:].copy()
            p1, p2 = np.empty_like(p), np.empty_like(p)
            q1, q2 = np.empty_like(q), np.empty_like(q)
            n0 = kernels.stoppingCount(g, nr)
            data = g["data"] if kind == "likelihood" else _unpack(g)
            expected, _ = referenceEmMap(data, p, q)
            update, like = sqp.updateBlas, kernels.loglikeMissing
            seen = []

            def checkUpdate(*a, **kw):
                if a[9]:
                    self.assertLessEqual(kw.get("n0", 0) + len(a[3]), 9)
                else:
                    self.assertEqual(len(a[3]), 17)
                    np.testing.assert_array_equal(a[3][9:], anchor)
                seen.append(a[9])
                return update(*a, **kw)

            def checkLike(X, a, b):
                np.testing.assert_array_equal(b[9:], anchor)
                return like(X, a, b)

            with self.subTest(kind=kind), patch.object(sqp, "updateBlas", side_effect=checkUpdate):
                S = functions.sqpState(p, q, n_chunk=6)
                Z = functions.zalState(p, q)
                functions.sqpZal(g, p, q, p1, p2, q1, q2, S, Z, anchor)
                np.testing.assert_array_equal(q1[9:], anchor)
                np.testing.assert_array_equal(q2[9:], anchor)
                functions._emMaps(g, p, q, np.zeros_like(q), p1, p2, q1, q2, anchor)
                np.testing.assert_allclose(p1, expected, atol=2e-12, rtol=2e-12)
                np.testing.assert_array_equal(q1[9:], anchor)
                np.testing.assert_array_equal(q2[9:], anchor)
                for fixed in (False, True):
                    functions._emCandidate(
                        g,
                        p,
                        q,
                        None if fixed else p1,
                        None if fixed else p2,
                        q1,
                        q2,
                        np.zeros_like(q),
                        checkLike,
                        like(g, p, q),
                        anchor,
                    )
                    np.testing.assert_array_equal(q1[9:], anchor)
                    np.testing.assert_array_equal(q2[9:], anchor)
                with (
                    patch.object(kernels, "loglike", side_effect=checkLike),
                    patch.object(kernels, "loglikeMissing", side_effect=checkLike),
                ):
                    res = functions.hybridRun(g, p, q, nr, anchor, {**run, "L0": 1e99})
                np.testing.assert_array_equal(q[9:], anchor)
            self.assertIn(True, seen)
            self.assertIn(False, seen)
            self.assertAlmostEqual(res["like"], like(g, p, q), delta=1e-8)
            self.assertEqual(kernels.stoppingCount(g, nr), n0)
            assertValid(p, q)

    def test_frozen_rows_must_be_valid_independent_snapshots(self):
        g, p, q, _ = makeEmFixture("packed", 29, 13, 3)
        nr, _ = _controls(g)
        bad = [
            q[-6:],
            np.empty((0, 3)),
            q.copy(),
            np.ones((6, 3)),
            np.full((6, 3), np.nan),
            np.ones((6, 2)),
            q[-6:, ::-1],
        ]
        for y in bad:
            with self.subTest(shape=y.shape), self.assertRaises(ValueError):
                kernels.validateOptimizerState(g, p, q, nr, y)
        y = q[-6:].copy()
        kernels.validateOptimizerState(g, p, q, nr, y)
        out = np.zeros_like(q)
        kernels.superQ(out, y)
        np.testing.assert_array_equal(out[-6:], y)
        np.testing.assert_array_equal(out[:-6], 0)

    def test_cuda_anchor_storage_and_resident_launch_preserve_physical_dimensions(self):
        M, N, K, stop = 19, 13, 5, 7
        p = np.full((M, K), 0.4)
        q = np.full((N, K), 1 / K)
        q[stop:] = np.random.default_rng(32).dirichlet(np.ones(K), N - stop)
        y, out = q[stop:].copy(), np.empty_like(q)
        seen = []

        def qMap(grid, block, args, shared_mem):
            self.assertEqual(grid, (stop,))
            self.assertEqual(args[2], N)
            args[-1][:stop] = 1 / K
            seen.append("q")

        def pMap(grid, block, args, shared_mem):
            self.assertEqual(grid, (M,))
            self.assertEqual(args[2], N)
            np.testing.assert_array_equal(args[-2][stop:], y)
            args[-1][:] = p
            seen.append("p")

        D = {
            "cp": np,
            "np": np,
            "N": N,
            "M": M,
            "K": K,
            "dims": (M, N, 4),
            "block": 64,
            "sqp_mem": 32,
            "G": object(),
            "q_sqp": qMap,
            "p_sqp": pMap,
        }
        gpu._prepareSupervision(D, y)
        self.assertEqual(gpu._supervisionBytes(np, y), y.nbytes)
        self.assertEqual(D["q_stop"], stop)
        gpu._residentMap(D, p, q, np.empty_like(p), out)
        self.assertEqual(seen, ["q", "p"])
        np.testing.assert_array_equal(out[stop:], y)

    def test_cuda_streamed_sqp_and_em_skip_frozen_owners_but_keep_all_p_samples(self):
        M, N, K, stop = 19, 13, 5, 7
        p = np.full((M, K), 0.4)
        q = np.random.default_rng(33).dirichlet(np.ones(K), N)
        y, out = q[stop:].copy(), np.empty_like(q)
        tiles = ((0, 8, 8, object()), (8, M, M - 8, object()))
        seen = []

        def accumulate(grid, block, args, shared_mem):
            self.assertEqual(grid, (stop,))
            self.assertEqual(args[2], N)
            seen.append("q")

        def solve(grid, block, args):
            self.assertEqual(args[0], stop)
            args[-1][:stop] = 1 / K

        def pMap(grid, block, args, shared_mem):
            self.assertEqual(args[2], N)
            self.assertEqual(len(args[-2]), N)
            np.testing.assert_array_equal(args[-2][stop:], y)
            seen.append("p")

        D = {
            "cp": np,
            "np": np,
            "N": N,
            "M": M,
            "K": K,
            "dims": (N, 4),
            "block": 64,
            "stats_mem": 32,
            "g_q": np.empty_like(q),
            "H_q": np.empty((N, K, K)),
            "q_acc": accumulate,
            "q_solve": solve,
            "p_map": pMap,
            "em": {"q_mem": 32, "p_mem": 64, "q_em": accumulate, "p_em": pMap, "q_em_solve": solve},
        }
        gpu._prepareSupervision(D, y)
        with patch.object(gpu, "_backendTiles", side_effect=lambda _: iter(tiles)):
            gpu._streamedMap(D, p, q, np.empty_like(p), out)
            np.testing.assert_array_equal(out[stop:], y)
            gpu._streamedEmMap(D, p, q, np.empty_like(p), out)
            gpu._superQ(D, out)
        self.assertEqual(seen.count("p"), 4)
        self.assertEqual(seen.count("q"), 4)
        np.testing.assert_array_equal(out[stop:], y)


### Exercise the same restart driver with actual resident and streamed CUDA kernels
class CudaRestartTest(unittest.TestCase):
    def test_fitted_anchors_survive_all_scores_and_cpu_rescue(self):
        with cudaSession() as cp:
            for kind in ("packed", "likelihood"):
                for K in (3, 5, 17):
                    g, P, Q, _ = makeEmFixture(kind, 79, 41, K)
                    nr, run = _controls(g, cuda=True, it=4)
                    y = Q[21:].copy()
                    for streamed in (False, True):
                        p, q = P.copy(), Q.copy()
                        if streamed:
                            build = (
                                gpu._likelihoodStreamedBackend
                                if kind == "likelihood"
                                else gpu._streamedBackend
                            )
                            D = build(
                                cp,
                                np,
                                g,
                                p,
                                q,
                                max_bytes=11 * g["data"][0].nbytes,
                                prefetch=False,
                                exact=True,
                                mixed=True,
                            )
                        else:
                            build = (
                                gpu._likelihoodResidentBackend
                                if kind == "likelihood"
                                else gpu._residentBackend
                            )
                            D = build(cp, np, g, p, q, mixed=True)
                        gpu._prepareOptimizer(D, y, False)
                        score, seen = D["likelihood"], []

                        def check(D, a, b):
                            np.testing.assert_array_equal(b.get()[21:], y)
                            L = score(D, a, b)
                            seen.append(L)
                            return L

                        D["likelihood"] = check
                        with self.subTest(kind=kind, K=K, streamed=streamed):
                            gpu._superQ(D, D["Q"])
                            L = score(D, D["P"], D["Q"])
                            gpu._cpuEmProposal(
                                D,
                                g,
                                P,
                                D["P"],
                                D["Q"],
                                D["p1"],
                                D["p2"],
                                D["q1"],
                                D["q2"],
                                L,
                                y,
                                tol=float("inf"),
                            )
                            self.assertEqual(len(seen), 2)
                            with patch.object(gpu, "_selectBackend", return_value=D):
                                res = functions.hybridRun(g, p, q, nr, y, run)
                            np.testing.assert_array_equal(q[21:], y)
                            self.assertAlmostEqual(
                                res["like"], kernels.loglikeMissing(g, p, q), delta=2e-8
                            )
                            assertValid(p, q)
                        del D
                        gpu._releaseCuda(cp)

    def test_cuda_subset_projection_and_full_data_selection(self):
        with cudaSession():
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
                        patch.object(
                            utils, "_projectP", side_effect=AssertionError("CPU projected")
                        ),
                        patch.object(gpu, "projectP", wraps=gpu.projectP) as project,
                        patch.object(functions, "hybridRun", wraps=functions.hybridRun) as stage,
                    ):
                        res = functions.hybridRun(g, p, q, nrm, None, run)
                        out = functions.restartRun(
                            g, p, q, nrm, np.random.default_rng(391), run, res, 2
                        )
                    self.assertEqual(project.call_count, 4)
                    self.assertEqual(stage.call_count, 9)
                    self.assertGreaterEqual(out["like"], res["like"])
                    self.assertAlmostEqual(out["like"], kernels.loglikeMissing(g, p, q), delta=1e-8)
                    assertValid(p, q)

    def test_cuda_cli_multifile_likelihood_checkpoint_and_resume(self):
        with cudaSession():
            _checkCli(self, True)

    def test_restart_run_keeps_exact_best_state_under_nontransitive_scores(self):
        g, p0, q0, _ = makeEmFixture("packed", 29, 17, 3)
        nrm, run = _controls(g, cuda=False, it=1)
        p, q = p0.copy(), q0.copy()
        # Craft real non-transitive scoreImproves: Restart 2 Track 1 has top=True, ok=False
        s0 = -1000.0
        full_scores = iter([s0 + 1.5e-9, s0 + 2.1e-9, s0 - 5.0, s0 + 2.7e-9])
        states = []

        def fakeFit(X, a, b, *args, **kwargs):
            # Subset refinement calls pass a non-None supervision/held-out vector y
            if args[1] is not None:
                return {"like": s0, "iter": 1, "elapsed": 0.0, "conv": False, "status": "limit"}
            idx = len(states)
            val = next(full_scores)
            a.fill(0.2 + 0.1 * idx)
            b[:] = np.full_like(b, 1.0 / b.shape[1])
            b[:, 0] = 0.2 + 0.1 * idx
            b[:, 1] = 0.5 - 0.1 * idx
            b[:, 2] = 0.3
            states.append((a.copy(), b.copy(), val))
            # Omit "elapsed" on the final restart to verify safe default handling
            out = {"like": val, "iter": idx + 1, "conv": False, "status": "iteration limit"}
            if idx < 3:
                out["elapsed"] = 0.1
            return out

        def fakeMutate(a, b, rng, idx):
            return a.copy(), b.copy()

        res0 = {"like": s0, "iter": 1, "elapsed": 0.1, "conv": False, "status": "iteration limit"}
        with (
            patch.object(defaults, "INITIALIZATION_MARKERS", 100),
            patch.object(functions, "hybridRun", side_effect=fakeFit),
            patch.object(utils, "_mergeSplit", side_effect=fakeMutate),
        ):
            out = functions.restartRun(g, p, q, nrm, np.random.default_rng(7), run, res0, 2)
        self.assertEqual(out["like"], s0 + 2.7e-9)
        np.testing.assert_array_equal(p, states[3][0])
        np.testing.assert_array_equal(q, states[3][1])


if __name__ == "__main__":
    unittest.main()
