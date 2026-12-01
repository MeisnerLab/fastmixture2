"""Regression tests for block bootstrap uncertainty on CPU and CUDA."""

__author__ = "Jonas Meisner"

import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import (
    FakeStream,
    bootstrapStep,
    calledToLikelihood,
    cudaEmpty,
    cudaSession,
    fakeCupy,
    makeEmFixture,
    makeFixture,
    makeLikelihoodFixture,
    packGenotypes,
    writePlink,
)

from fastmixture2 import defaults, functions, gpu, kernels, sqp, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser

M, N, K, G0, P, Q = makeFixture()
G = packGenotypes(G0)


### Check CPU block bootstrap maps, ZAL weights, safeguards, and CLI controls
class BootstrapTest(unittest.TestCase):
    def test_bootstrap_loop_variance_tolerance_and_stall_status(self):
        values = np.array([[[0.2, 0.8]], [[0.6, 0.4]], [[0.7, 0.3]]])
        dev = SimpleNamespace(
            subtract=np.subtract,
            multiply=np.multiply,
            add=np.add,
            maximum=np.maximum,
            sqrt=np.sqrt,
            asnumpy=MagicMock(side_effect=np.copy),
        )
        for lib in (np, dev):
            with self.subTest(device=lib is dev):
                S = tuple(np.zeros((1, 2)) for _ in range(5))
                rows = iter(values)

                def reset(_u, _w):
                    S[0][:] = next(rows)
                    return -10.0

                with redirect_stdout(StringIO()):
                    se = functions.bootLoop(
                        5,
                        S,
                        np.random.default_rng(7),
                        {"boot": 3, "block": 2},
                        reset,
                        lambda L, _u, _w: L,
                        lib,
                    )
                np.testing.assert_allclose(se, values.std(axis=0, ddof=1), atol=1e-14, rtol=1e-14)
        dev.asnumpy.assert_called_once()

        for tole, calls in ((None, 12), (1e-3, 3)):
            with self.subTest(tolerance=tole):
                S = tuple(np.zeros((1, 2)) for _ in range(5))
                count = MagicMock(return_value=2000.0)
                step = MagicMock(side_effect=lambda L, _u, _w: L + 1.0)
                run = {"boot": 3, "block": 2, "boot_iter": 4, "boot_count": count}
                if tole is not None:
                    run["boot_tole"] = tole
                with redirect_stdout(StringIO()):
                    functions.bootLoop(
                        5, S, np.random.default_rng(212), run, lambda _u, _w: -100.0, step
                    )
                self.assertEqual(step.call_count, calls)
                self.assertEqual(count.call_count, 0 if tole is None else 3)

        S = tuple(np.zeros((1, 2)) for _ in range(5))
        run = {
            "boot": 2,
            "block": 2,
            "boot_iter": 5,
            "boot_tole": 1.0,
            "boot_count": lambda _u, _w: 2000.0,
            "boot_status": lambda: "stalled optimization",
        }
        out = StringIO()
        step = MagicMock(side_effect=lambda L, _u, _w: L)
        with redirect_stdout(out):
            functions.bootLoop(5, S, np.random.default_rng(216), run, lambda _u, _w: -100.0, step)
        self.assertEqual(step.call_count, 2)
        self.assertIn("Bootstrap refit status: Stalled optimization=2.", out.getvalue())
        self.assertNotIn("converged", out.getvalue())

    def test_bootstrap_reports_every_refit_and_completed_replicate(self):
        for stall in (False, True):
            out = StringIO()
            with (
                redirect_stdout(out),
                patch.object(out, "isatty", return_value=True),
                patch.object(
                    functions, "_bootstrapStep", side_effect=lambda *a: a[-2] + (not stall)
                ),
            ):
                functions.bootRun(
                    G,
                    P,
                    Q,
                    None,
                    np.random.default_rng(5),
                    {"boot": 2, "block": 17, "boot_iter": 3},
                )
            text = out.getvalue()
            for r in (1, 2):
                self.assertIn(f"Bootstrap replicates: {r}/2", text)
                for i in range(1, 2 if stall else 4):
                    self.assertIn(f"Bootstrap replicate: {r}/2 | Refit: {i}/3 | Log-like:", text)
            self.assertEqual(text.count("| Refit:"), 2 if stall else 6)

    def test_bootstrap_dispatches_to_cuda_and_validates_factors_before_allocating(self):
        rng, run = np.random.default_rng(5), {"gpu": True, "boot": 2, "block": 17}
        with patch.object(gpu, "bootRun", return_value="CUDA") as call:
            self.assertEqual(functions.bootRun(G, P, Q, None, rng, run), "CUDA")
        call.assert_called_once_with(G, P, Q, None, rng, run)

        for kind in ("packed", "likelihood"):
            X, p, q, _ = makeEmFixture(kind, 31, 13, 3)
            cases = (
                (p[:-1].copy(), q, None, "dimensions"),
                (p.astype(np.float32), q, None, "float64"),
                (p, q * 2, None, "simplex"),
                (p, p[:13], None, "overlap"),
                (p, q, np.full(13, 4, np.uint8), "supervision"),
            )
            for device in (False, True):
                for fixed in (False, True):
                    for a, b, y, error in cases:
                        with (
                            self.subTest(kind=kind, device=device, fixed=fixed, error=error),
                            patch.object(
                                functions,
                                "sqpState",
                                side_effect=AssertionError("Refit allocation"),
                            ),
                            patch.object(
                                gpu, "_loadCupy", side_effect=AssertionError("CUDA setup")
                            ),
                            self.assertRaisesRegex(ValueError, error),
                        ):
                            functions.bootRun(
                                X,
                                a,
                                b,
                                y,
                                np.random.default_rng(5),
                                {"boot": 2, "block": 7, "gpu": device, "fixed": fixed},
                            )

    def test_bootstrap_controls_map_blocks_and_cli_validation(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            prefix = root / "panel"
            prefix.with_suffix(".bed").touch()
            prefix.with_suffix(".fam").touch()
            prefix.with_suffix(".bim").write_text(
                "".join(f"1 rs{j} {j} {j + 1} A C\n" for j in range(51))
                + "".join(f"2 rs{j} {j - 51} {j + 1} A C\n" for j in range(51, 101))
            )
            args = parser.parse_args(["--bfile", str(prefix), "-k", "3", "--bootstrap", "20"])
            app._validateArgs(args)
            self.assertEqual(utils.bootBlock(prefix, 101), (11, ((0, 51), (51, 101))))
            self.assertEqual(utils.bootBlock(prefix, 101, 7), (7, ((0, 51), (51, 101))))
            self.assertEqual(utils.bootBlock(None, 101, 7), (7, None))

            # Chromosomes without a usable map do not bias mapped SNP density
            prefix.with_suffix(".bim").write_text(
                "".join(f"1 rs{j} {j} {j + 1} A C\n" for j in range(51))
                + "".join(f"2 rs{j} 0 {j + 1} A C\n" for j in range(51, 101))
            )
            self.assertEqual(utils.bootBlock(prefix, 101), (11, ((0, 51), (51, 101))))

            weight = np.full(10, 99, dtype=np.uint32)
            rng = MagicMock()
            rng.integers.side_effect = lambda low, high, size, dtype: np.full(
                size, high - 1, dtype=dtype
            )
            u, w = functions.bootWeights(10, 4, rng, ((0, 5), (5, 10)), weight)
            np.testing.assert_array_equal(u, [1, 2, 3, 4, 6, 7, 8, 9])
            np.testing.assert_array_equal(w, [2, 1, 1, 1, 2, 1, 1, 1])
            self.assertEqual(
                (int(weight.sum()), int(weight[:5].sum()), int(weight[5:].sum())), (10, 5, 5)
            )

            prefix.with_suffix(".bim").write_text("1 rs1 0 1 A C\n2 rs2 0 2 A C\n1 rs3 1 3 A C\n")
            with self.assertRaisesRegex(ValueError, "chromosomes are not contiguous"):
                utils.bootBlock(prefix, 3, 1)

            with self.assertRaisesRegex(ValueError, "at least two replicates"):
                app._validateArgs(
                    parser.parse_args(
                        [
                            "--bfile",
                            str(prefix),
                            "-k",
                            "3",
                            "--bootstrap",
                            "1",
                            "--bootstrap-block",
                            "5",
                        ]
                    )
                )
            with self.assertRaisesRegex(
                ValueError, "Beagle bootstrap requires --bootstrap-block in SNPs"
            ):
                app._validateArgs(
                    parser.parse_args(["--beagle", str(root / "x.gz"), "-k", "3", "--bootstrap"])
                )

        base = ["--bfile", "panel", "-k", "3"]
        args = parser.parse_args(
            base + ["--bootstrap", "2", "--bootstrap-iter", "7", "--bootstrap-tole", "1e-6"]
        )
        with patch.object(app.os.path, "isfile", return_value=True):
            app._validateArgs(args)
        self.assertEqual((args.bootstrap_iter, args.bootstrap_tole), (7, 1e-6))
        for opts, msg in (
            (["--bootstrap-iter", "7"], "require --bootstrap"),
            (["--bootstrap-tole", "1e-6"], "require --bootstrap"),
            (["--bootstrap", "2", "--bootstrap-iter", "0"], "iteration"),
            (["--bootstrap", "2", "--bootstrap-tole", "-1"], "tolerance"),
            (["--bootstrap", "2", "--bootstrap-tole", "nan"], "tolerance"),
        ):
            with self.subTest(options=opts), self.assertRaisesRegex(ValueError, msg):
                app._validateArgs(parser.parse_args(base + opts))

    def test_weighted_stopping_counts_exclude_missing_and_uniform_entries(self):
        called = np.array([[0, 9, 2, 1], [9, 9, 9, 9], [1, 0, 9, 2]], np.uint8)
        u, w = np.arange(3, dtype=np.uint32), np.array([2, 7, 3], np.uint32)
        self.assertEqual(kernels.stoppingCountWeighted(packGenotypes(called), u, w), 15.0)
        L = np.full((4, 4, 3), np.float32(1 / 3), np.float32)
        L[0, :2] = [0.8, 0.1, 0.1]
        L[2] = [0.1, 0.8, 0.1]
        X = kernels.likelihoodData(L)
        self.assertEqual(kernels.stoppingCountWeighted(X, u, w), 16.0)
        ue, we = np.arange(4, dtype=np.uint32), np.append(w, np.uint32(100)).astype(np.uint32)
        self.assertEqual(kernels.stoppingCountWeighted(X, ue, we), 16.0)

    def test_bootstrap_cli_writes_annotated_standard_errors(self):
        geno = G0[:80, :40]
        parser = buildParser()
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            prefix = root / "tiny"
            out = root / "fit"
            bim = "".join(f"1 rs{j} {j / 10} {j + 1} A C\n" for j in range(geno.shape[0]))
            writePlink(prefix, geno, bim=bim)
            args = parser.parse_args(
                [
                    "--bfile",
                    str(prefix),
                    "-k",
                    "3",
                    "--iter",
                    "1",
                    "--bootstrap",
                    "2",
                    "--bootstrap-block",
                    "10",
                    "--write-info",
                    "--no-freqs",
                    "--out",
                    str(out),
                ]
            )
            console = StringIO()
            with redirect_stdout(console):
                app.main(args)
            qth = Path(f"{out}.K3.s42.Q_se")
            self.assertTrue(qth.is_file())
            self.assertEqual(qth.read_text().splitlines()[0], "FID\tIID\tPOP1\tPOP2\tPOP3")
            se = np.loadtxt(qth, skiprows=1, usecols=range(2, 5))
            self.assertTrue(np.all(np.isfinite(se)) and np.all(se >= 0.0))
            self.assertIn("Bootstrap uncertainty using 2 replicates.", console.getvalue())
            self.assertIn("Refit iteration limit: 3", console.getvalue())
            self.assertIn(f"Saved Q standard errors as {qth}", console.getvalue())
            log = Path(f"{out}.K3.s42.log").read_text()
            self.assertIn("| 2 replicates | blocks of 10 SNPs |", log)
            self.assertIn("10 SNPs | 1 chromosome | up to 3 SQP/ZAL refit iterations | CPU", log)
            self.assertNotIn("\tBootstrap replicates:", log)
            self.assertIn(f"\tQ standard errors: {qth}\n", log)
            self.assertEqual(se.shape, (geno.shape[1], 3))
            self.assertIn(
                f"\tQ standard-error values: {geno.shape[1]} samples x 3 components = {se.size}\n",
                log,
            )
            self.assertIn("\tIdentifiers: FID/IID in Q and Q_se\n", log)
            self.assertNotIn("\tP values:", log)
            self.assertNotIn("\tP matrix:", log)

    def test_weighted_bootstrap_map_matches_materialized_markers(self):
        _, gl, pl, ql = makeLikelihoodFixture(M=60, N=20)
        cases = (
            ("packed", G, G0, P, Q, 17, 211, 1e-12, 1e-12),
            ("likelihood", gl, gl["data"], pl, ql, 11, 73, 2e-12, 2e-12),
        )
        for kind, X, raw, p0, q0, block, seed, p_tol, q_tol in cases:
            m = p0.shape[0]
            u, w = functions.bootWeights(m, block, np.random.default_rng(seed))
            s = np.repeat(u, w)
            idx, one = np.arange(m, dtype=np.uint32), np.ones(m, dtype=np.uint32)
            dup = (
                kernels.likelihoodData(np.ascontiguousarray(raw[s]))
                if kind == "likelihood"
                else packGenotypes(raw[s])
            )
            for fixed in (False, True):
                with self.subTest(kind=kind, fixed=fixed):
                    p, q = p0.copy(), q0.copy()
                    p_exp, q_exp = p0[s].copy(), q0.copy()
                    L = bootstrapStep(X, p, q, u, w, fixed)
                    L_exp = bootstrapStep(dup, p_exp, q_exp, idx, one, fixed)
                    np.testing.assert_allclose(p[s], p_exp, atol=p_tol, rtol=p_tol)
                    np.testing.assert_allclose(q, q_exp, atol=q_tol, rtol=p_tol)
                    np.testing.assert_allclose(L, L_exp, atol=1e-10, rtol=p_tol)
                    if fixed:
                        np.testing.assert_array_equal(p, p0)

    def test_weighted_sqp_maps_match_repeated_markers_with_readonly_storage(self):
        u = np.array([0, 2, 3, 5, 8, 10, 13, 19, 21, 25, 31, 36], np.uint32)
        w = np.array([1, 3, 0, 2, 4, 0, 1, 2, 1, 3, 2, 1], np.uint32)
        s = np.repeat(u, w)
        for k in (3, 8, 64):
            for kind in ("packed", "likelihood"):
                for mode in ("joint", "fixed", "supervised"):
                    with self.subTest(K=k, kind=kind, mode=mode):
                        Xg, Pg, Qg, _ = makeEmFixture(kind, 37, 67, k)
                        data = Xg["data"]
                        data.flags.writeable = False
                        if kind == "packed":
                            X = kernels.packedGenotypes(data[s].copy(), Qg.shape[0])
                        else:
                            X = kernels.likelihoodData(data[s].copy())
                        y = None
                        if mode == "supervised":
                            y = np.zeros(Qg.shape[0], np.uint8)
                            y[:3] = [1, 2, 3]
                            kernels.superQ(Qg, y)
                        fixed = mode == "fixed"
                        p, pr = (None, None) if fixed else (Pg.copy(), Pg[s].copy())
                        q, qr = np.full_like(Qg, np.nan), np.empty_like(Qg)
                        if fixed:
                            Pg.flags.writeable = False
                        S = functions.sqpState(Pg, Qg, 7, 6, fixed=fixed)
                        Sr = functions.sqpState(Pg[s].copy(), Qg, s.size, 6, fixed=fixed)
                        functions.sqpMap(Xg, Pg, Qg, p, q, S, y, u, w)
                        functions.sqpMap(X, Pg[s].copy(), Qg, None, qr, Sr, y)
                        np.testing.assert_allclose(q, qr, atol=2e-10, rtol=2e-9)
                        if fixed:
                            self.assertFalse(Pg.flags.writeable)
                        else:
                            gl = kernels.isLikelihood(X)
                            g = np.empty((0, 0), np.uint8) if gl else X["data"]
                            L = X["data"] if gl else np.empty((0, 0, 3), np.float32)
                            with Sr["blas"][0].limit(limits=1, user_api="blas"):
                                sqp.updateBlas(
                                    g,
                                    L,
                                    Pg[s].copy(),
                                    q,
                                    pr,
                                    Sr["hp"],
                                    Sr["gp"],
                                    Sr["B"],
                                    Sr["blas"][1],
                                    False,
                                    gl,
                                    Qg.shape[0],
                                    radius=defaults.LIKELIHOOD_TRUST_RADIUS,
                                )
                            np.testing.assert_allclose(p[s], pr, atol=2e-10, rtol=2e-9)
                            keep = np.ones(Pg.shape[0], bool)
                            keep[u[w > 0]] = False
                            np.testing.assert_array_equal(p[keep], Pg[keep])
                        if y is not None:
                            np.testing.assert_array_equal(q[y > 0], Qg[y > 0])

    def test_weighted_zal_products_proposals_and_unused_rows(self):
        rng = np.random.default_rng(214)
        m, n, k = 13, 7, 3
        w = np.array([0, 1, 3, 0, 2, 1, 4, 0, 1, 2, 1, 0, 3], np.uint32)
        s = np.repeat(np.arange(m), w)
        Q0 = rng.dirichlet(np.ones(k), n)
        Q1 = rng.dirichlet(np.ones(k), n)
        Q2 = rng.dirichlet(np.ones(k), n)
        for fixed in (False, True):
            P0 = rng.uniform(0.2, 0.8, (0 if fixed else m, k))
            P1 = P0 + rng.normal(0.0, 0.01, P0.shape)
            P2 = P1 + rng.normal(0.0, 0.01, P0.shape)
            Z = functions.zalState(P0, Q0)
            Zr = functions.zalState(P0 if fixed else P0[s].copy(), Q0)
            for j in range(3):
                with self.subTest(fixed=fixed, depth=j + 1):
                    p1, p2, q1, q2 = P1.copy(), P2.copy(), Q1.copy(), Q2.copy()
                    pr1 = p1.copy() if fixed else p1[s].copy()
                    pr2 = p2.copy() if fixed else p2[s].copy()
                    qr1, qr2 = q1.copy(), q2.copy()
                    ok = functions._zalExtrapolate(P0, Q0, p1, p2, q1, q2, Z, w=w)
                    ref = functions._zalExtrapolate(
                        P0 if fixed else P0[s].copy(), Q0, pr1, pr2, qr1, qr2, Zr
                    )
                    self.assertEqual(ok, ref)
                    np.testing.assert_allclose(q1, qr1, atol=2e-9, rtol=np.finfo(np.float32).eps)
                    if not fixed:
                        np.testing.assert_allclose(
                            p1[s], pr1, atol=2e-9, rtol=np.finfo(np.float32).eps
                        )
                    d = Z["n"]
                    self.assertEqual(d, Zr["n"])
                    if d:
                        args = [Z[x][:d].reshape(d, -1) for x in ("up", "vp", "uq", "vq")]
                        refs = [Zr[x][:d].reshape(d, -1) for x in ("up", "vp", "uq", "vq")]
                        A, b = functions._zalProducts(*args, j, w=w)
                        Ar, br = functions._zalProducts(*refs, j)
                        np.testing.assert_allclose(A, Ar, atol=1e-12, rtol=1e-12)
                        np.testing.assert_allclose(b, br, atol=1e-12, rtol=1e-12)

        # Zero-weight rows are skipped cleanly during insertion and correction
        rng = np.random.default_rng(213)
        X = rng.uniform(0.2, 0.8, (7, 3))
        X1, X2 = X + 0.01, X + 0.025
        w7 = np.array([0, 1, 3, 0, 2, 0, 1], np.uint32)
        X1[w7 == 0], X2[w7 == 0] = np.nan, np.nan
        u, v = np.full(X.shape, np.nan, np.float32), np.full(X.shape, np.nan, np.float32)
        kernels.zalInsert(X, X1, X2, u, v, w7)
        np.testing.assert_array_equal(u[w7 == 0], 0)
        np.testing.assert_array_equal(v[w7 == 0], 0)
        np.testing.assert_array_equal(u[w7 > 0], (X1[w7 > 0] - X[w7 > 0]).astype(np.float32))
        np.testing.assert_array_equal(v[w7 > 0], (X2[w7 > 0] - X1[w7 > 0]).astype(np.float32))
        V = rng.normal(0.0, 0.01, (3, *X.shape)).astype(np.float32)
        V[:, w7 == 0] = np.nan
        a = np.array([0.1, -0.2, 0.3], np.float32)
        expected = X.copy()
        expected[w7 > 0] -= np.einsum("i,ijk->jk", a, V[:, w7 > 0], optimize=False)
        out = X.copy()
        functions._zalCorrect(out, V, a, w=w7)
        np.testing.assert_allclose(out[w7 > 0], expected[w7 > 0], atol=1e-9, rtol=0)
        np.testing.assert_array_equal(out[w7 == 0], X[w7 == 0])

    def test_bootstrap_resets_zal_history_and_row_weights_for_each_draw(self):
        seen = []

        def step(*args):
            u, w, Z, L = args[8], args[9], args[-3], args[-2]
            seen.append((Z["n"], Z["i"], Z["w"].copy()))
            expected = np.zeros(M, np.uint32)
            expected[u] = w
            np.testing.assert_array_equal(Z["w"], expected)
            Z["n"], Z["i"] = 3, 2
            return L

        with (
            patch.object(functions, "_bootstrapStep", side_effect=step),
            redirect_stdout(StringIO()),
        ):
            functions.bootRun(G, P, Q, None, np.random.default_rng(215), {"boot": 4, "block": 17})
        self.assertEqual(len(seen), 4)
        self.assertTrue(all(n == 0 and i == 0 for n, i, _ in seen))
        self.assertTrue(any(not np.array_equal(seen[0][2], x[2]) for x in seen[1:]))

    def test_rejected_refits_stop_without_changing_standard_errors(self):
        step, weights = functions._bootstrapStep, functions.bootWeights
        for fixed in (False, True):
            results, counts, accepted = [], [], []
            for keep_going in (False, True):
                calls, within, rep = 0, 0, -1

                def draw(*args):
                    nonlocal within, rep
                    within = 0
                    rep += 1
                    return weights(*args)

                def candidate(*args):
                    nonlocal calls, within
                    calls += 1
                    within += 1
                    if within == 1:
                        if keep_going:
                            p, q, gain = accepted[rep]
                            if not fixed:
                                args[1][:] = p
                            args[2][:] = q
                            return args[-2] + gain
                        out = step(*args)
                        self.assertGreater(out, args[-2])
                        accepted.append((args[1].copy(), args[2].copy(), out - args[-2]))
                        return out
                    L = args[-2]
                    return np.nextafter(L, np.inf) if keep_going else L

                with (
                    patch.object(functions, "bootWeights", side_effect=draw),
                    patch.object(functions, "_bootstrapStep", side_effect=candidate),
                    redirect_stdout(StringIO()),
                ):
                    results.append(
                        functions.bootRun(
                            G,
                            P,
                            Q,
                            None,
                            np.random.default_rng(223),
                            {"boot": 5, "block": 17, "boot_iter": 6, "fixed": fixed},
                        )
                    )
                counts.append(calls)
            self.assertEqual(counts, [10, 30])
            np.testing.assert_array_equal(*results)
            self.assertTrue(np.any(results[0] > 0))

    def test_bootstrap_run_is_online_and_preserves_estimates(self):
        p, q = P.copy(), Q.copy()
        p.flags.writeable = q.flags.writeable = False
        run = {"boot": 3, "block": M, "log": [].append}
        for fixed, seed in ((False, 223), (True, 227)):
            with redirect_stdout(StringIO()):
                se = functions.bootRun(
                    G, p, q, None, np.random.default_rng(seed), {**run, "fixed": fixed}
                )
            np.testing.assert_array_equal(p, P)
            np.testing.assert_array_equal(q, Q)
            np.testing.assert_allclose(se, 0.0, atol=1e-13, rtol=0)

    def test_weighted_likelihood_matches_repeated_markers(self):
        called, gl, pl, ql = makeLikelihoodFixture(M=37, N=13)
        called[0, 0] = 9
        u, w = functions.bootWeights(37, 7, np.random.default_rng(8431))
        s = np.repeat(u, w)
        for data in (packGenotypes(called), gl):
            with self.subTest(likelihood=kernels.isLikelihood(data), packed=kernels.isPacked(data)):
                dup = (
                    kernels.likelihoodData(gl["data"][s].copy())
                    if data is gl
                    else packGenotypes(called[s].copy())
                )
                L_ref = kernels.loglikeMissing(dup, pl[s].copy(), ql)
                self.assertAlmostEqual(kernels.loglikeWeighted(data, pl, ql, u, w), L_ref, places=9)

    def test_bootstrap_sqp_scores_every_proposal_and_uses_em_rescue(self):
        cases = (
            ((np.nan,), False, -100.0, 0),
            ((-110.0,), False, -100.0, 0),
            ((-110.0,), True, -80.0, 4),
            ((-90.0, np.nan), False, -90.0, 1),
            ((-90.0, -95.0), False, -90.0, 1),
            ((-90.0, -80.0, np.nan), False, -80.0, 2),
            ((-90.0, -80.0, -85.0), False, -80.0, 2),
            ((-90.0, -80.0, -70.0), False, -70.0, 3),
            ((-100.0, -100.0, -100.0), True, -80.0, 4),
        )
        u = np.array([0, 2, 4], np.uint32)
        w = np.array([2, 1, 3], np.uint32)
        for fixed in (False, True):
            for scores, rescue, want, accepted in cases:
                with self.subTest(fixed=fixed, scores=scores, rescue=rescue):
                    P0, Q0 = np.full((7, 2), 0.4), np.full((5, 2), 0.5)
                    p, q = P0.copy(), Q0.copy()
                    p1, p2 = (None, None) if fixed else (P0.copy(), P0.copy())
                    q1, q2 = np.empty_like(Q0), np.empty_like(Q0)
                    Z = functions.zalState(P0[:0] if fixed else P0, Q0)
                    Z["w"] = np.zeros(P0.shape[0], np.uint32)
                    Z["w"][u] = w
                    maps = 0

                    def state(p, q, j):
                        q[:] = [0.1 + j * 0.07, 0.9 - j * 0.07]
                        if p is not None and p.size:
                            p[u] = 0.4 + j * 0.03

                    def sqpMap(_G, p, q, po, qo, S, y, markers, weights):
                        nonlocal maps
                        np.testing.assert_array_equal(markers, u)
                        np.testing.assert_array_equal(weights, w)
                        maps += 1
                        state(po, qo, maps)

                    def zal(p, q, p1, p2, q1, q2, Z, y=None, w=None):
                        state(p1, q1, 3)
                        Z["n"], Z["i"] = 1, 1
                        return True

                    def em(*args, **kwargs):
                        if rescue:
                            state(None if fixed else args[1], args[2], 4)
                            return -80.0
                        return args[-3]

                    with (
                        patch.object(functions, "sqpMap", side_effect=sqpMap),
                        patch.object(functions, "_zalExtrapolate", side_effect=zal),
                        patch.object(kernels, "loglikeWeighted", side_effect=scores) as score,
                        patch.object(functions, "_bootstrapEmStep", side_effect=em) as fallback,
                    ):
                        L = functions._bootstrapStep(
                            np.zeros((7, 5), np.uint8),
                            p,
                            q,
                            np.zeros_like(Q0),
                            p1,
                            p2,
                            q1,
                            q2,
                            u,
                            w,
                            None,
                            {},
                            Z,
                            -100.0,
                            fixed,
                        )
                    self.assertEqual(L, want)
                    self.assertEqual(score.call_count, len(scores))
                    self.assertEqual(fallback.call_count, int(accepted in (0, 4)))
                    if accepted:
                        qr, pr = Q0.copy(), P0.copy()
                        state(None if fixed else pr, qr, accepted)
                        np.testing.assert_allclose(q, qr, atol=0, rtol=0)
                        np.testing.assert_allclose(p, pr, atol=0, rtol=0)
                    else:
                        np.testing.assert_array_equal(q, Q0)
                        np.testing.assert_array_equal(p, P0)
                    if accepted != 3:
                        self.assertEqual((Z["n"], Z["i"]), (0, 0))

    def test_bootstrap_em_rescue_rejects_unsafe_acceleration_and_retains_unused_rows(self):
        _, gl, pl, ql = makeLikelihoodFixture(M=37, N=13)
        u = np.arange(0, 37, 2, dtype=np.uint32)
        w = np.ones(u.size, dtype=np.uint32)
        for fixed in (False, True):
            for scores in (
                (-90.0, -80.0, -95.0),
                (-90.0, -80.0, np.nan),
                (-90.0, -95.0),
                (-90.0, np.nan),
                (-110.0, -120.0),
                (np.nan,),
            ):
                with self.subTest(fixed=fixed, scores=scores):
                    p, q = pl.copy(), ql.copy()
                    S = {}
                    p1, p2, q1, q2 = (
                        np.empty_like(pl),
                        np.empty_like(pl),
                        np.empty_like(ql),
                        np.empty_like(ql),
                    )
                    with patch.object(kernels, "loglikeWeighted", side_effect=scores):
                        L = functions._bootstrapEmStep(
                            gl,
                            p,
                            q,
                            np.zeros_like(ql),
                            p1,
                            p2,
                            q1,
                            q2,
                            u,
                            w,
                            None,
                            -100.0,
                            S,
                            fixed,
                        )
                    np.testing.assert_array_equal(p[1::2], pl[1::2])
                    if not np.isfinite(scores[0]) or scores[0] < -100:
                        self.assertEqual(L, -100.0)
                        self.assertEqual(
                            S["status"],
                            "numerical failure"
                            if not np.isfinite(scores[0])
                            else "stalled optimization",
                        )
                        np.testing.assert_array_equal(p, pl)
                        np.testing.assert_array_equal(q, ql)
                    elif len(scores) == 3:
                        self.assertEqual(L, -80.0)
                        self.assertEqual(S["status"], "accepted")
                        np.testing.assert_array_equal(q, q2)
                        np.testing.assert_array_equal(p[u], pl[u] if fixed else p2[u])
                    else:
                        self.assertEqual(L, -90.0)
                        self.assertEqual(S["status"], "accepted")
                        np.testing.assert_array_equal(q, q1)
                        np.testing.assert_array_equal(p[u], pl[u] if fixed else p1[u])

    def test_three_iteration_bootstrap_against_long_and_converged_refits(self):
        rng = np.random.default_rng(8521)
        m, n = 200, 12
        Pm = np.tile([0.05, 0.95], (m, 1))
        Pm[::2] = Pm[::2, ::-1]
        Qm = np.column_stack((np.linspace(0.2, 0.8, n), np.linspace(0.8, 0.2, n)))
        called = rng.binomial(2, Pm @ Qm.T).astype(np.uint8)
        orient = called.copy()
        orient[::2] = 2 - orient[::2]

        def optimum(dosage):
            q = np.clip((0.95 - dosage / 2) / 0.9, 1e-5, 1 - 1e-5)
            return np.column_stack((q, 1 - q))

        Qm = optimum(orient.mean(axis=0))
        B, seed = 12, 8531
        rng = np.random.default_rng(seed)
        q_ref = []
        for _ in range(B):
            u, w = functions.bootWeights(m, 11, rng)
            q_ref.append(optimum(np.average(orient[u], axis=0, weights=w)))
        se_ref = np.std(q_ref, axis=0, ddof=1)
        L = calledToLikelihood(called)
        for data in (packGenotypes(called), kernels.likelihoodData(L)):
            with self.subTest(likelihood=kernels.isLikelihood(data), packed=kernels.isPacked(data)):
                se = {}
                for n_it in (3, 30, 300):
                    run = {"boot": B, "block": 11, "fixed": True, "boot_iter": n_it}
                    if n_it == 300:
                        run["boot_tole"] = 1e-11
                    with redirect_stdout(StringIO()):
                        se[n_it] = functions.bootRun(
                            data, Pm, Qm, None, np.random.default_rng(seed), run
                        )
                np.testing.assert_allclose(se[3], se_ref, atol=1e-5, rtol=2e-3)
                for n_it in (30, 300):
                    np.testing.assert_allclose(se[n_it], se_ref, atol=1e-7, rtol=1e-6)

    def test_boot_weights_dense_bincount_matches_exact_draws(self):
        M = 57
        segs = (((0, M),), ((0, 11), (11, 29), (29, 30), (30, M)))
        for seg in segs:
            for h in (1, 2, 3, 7, 13):
                with self.subTest(seg=seg, h=h):
                    u, w = functions.bootWeights(M, h, np.random.default_rng(77 + h), seg)
                    ref = np.zeros(M, dtype=np.uint32)
                    rng = np.random.default_rng(77 + h)
                    for a, z in seg:
                        span = z - a
                        bw = min(h, span)
                        hi = span - bw + 1
                        n = (span + bw - 1) // bw
                        for b, j0 in enumerate(rng.integers(0, hi, size=n, dtype=np.int64)):
                            d = min(bw, span - b * bw)
                            j = a + int(j0)
                            ref[j : j + d] += 1
                    u_ref = np.flatnonzero(ref).astype(np.uint32)
                    np.testing.assert_array_equal(u, u_ref)
                    np.testing.assert_array_equal(w, ref[u_ref])
                    self.assertEqual(int(w.sum()), M)


### Check weighted maps, safeguards, and online CUDA bootstrap uncertainty
class CudaBootstrapTest(unittest.TestCase):
    def test_cuda_bootstrap_sqp_sample_groups_and_streamed_offsets(self):
        u = np.array([1, 3, 4, 7, 9], np.uint32)
        w = np.array([2, 3, 1, 4, 2], np.uint32)
        P0 = np.full((u.size, 2), 0.4)
        Q0 = np.array([[0.3, 0.7], [0.6, 0.4], [0.4, 0.6], [0.7, 0.3], [0.2, 0.8]])
        y = np.array([1, 0, 0, 0, 0], np.uint8)
        qr = Q0 + np.dot(u, w) * np.array([1e-5, 2e-5])
        qr /= qr.sum(axis=1, keepdims=True)
        kernels.superQ(qr, y)
        pr = P0 + u[:, None] * qr.sum(axis=0) * 1e-4
        X = np.arange(10, dtype=np.uint8)[:, None]
        for n in (2, 4, len(Q0)):
            for stream in (False, True):
                for fixed in (False, True):
                    with self.subTest(n=n, stream=stream, fixed=fixed):
                        blas = SimpleNamespace(
                            getMathMode=lambda _h: 7, setMathMode=MagicMock(), CUBLAS_DEFAULT_MATH=0
                        )
                        cuda = SimpleNamespace(
                            cublas=blas,
                            device=SimpleNamespace(get_cublas_handle=lambda: 1),
                            get_current_stream=lambda: FakeStream(),
                        )
                        D = {
                            "cp": SimpleNamespace(cuda=cuda, sum=np.sum),
                            "np": np,
                            "u": u,
                            "w": w,
                            "L_row": np.empty(u.size),
                            "N": Q0.shape[0],
                            "K": 2,
                            "kern": {},
                            "fixed": fixed,
                            "tiled": {
                                "m": 2,
                                "n": 2,
                                "qn": n,
                                "g": np.empty((n, 2)),
                                "h": np.empty((n, 3)),
                            },
                        }
                        if stream:
                            D.update(
                                src=X,
                                chunk=3,
                                H=np.empty((3, 1), np.uint8),
                                B=cudaEmpty((3, 1), np.uint8),
                                idx=np.arange(3, dtype=np.uint32),
                            )
                        else:
                            D.update(G=X, s=u)
                        p, q = P0.copy(), Q0.copy()
                        p1, q1 = None if fixed else np.empty_like(P0), np.full_like(Q0, np.nan)

                        def stats(D, G, p, q, m0, n0, g, h, side, mixed, rows, counts, **_kw):
                            if _kw.get("first"):
                                g.fill(0)
                                h.fill(0)
                            ids = G[rows[m0 : m0 + p.shape[0]], 0].astype(float)
                            if side:
                                z = np.dot(ids, counts[m0 : m0 + p.shape[0]])
                                g += z * np.array([1.0, 2.0])
                            else:
                                np.testing.assert_array_equal(q, q1[n0 : n0 + q.shape[0]])
                                g += ids[:, None] * q.sum(axis=0)
                            h += 1.0

                        def solve(D, x, out, side, g, h):
                            out[:] = x + g * (1e-5 if side else 1e-4)
                            if side:
                                out /= out.sum(axis=1, keepdims=True)

                        def score(D, p, q, b, e, G, s):
                            np.testing.assert_array_equal(G[s, 0], u[b:e])
                            np.testing.assert_allclose(p[b:e], (P0 if fixed else pr)[b:e])
                            np.testing.assert_array_equal(q, q1)
                            D["L_row"][b:e] = D["w"][b:e] * G[s, 0]

                        with (
                            patch.object(gpu, "_bootTiles", wraps=gpu._bootTiles) as tiles,
                            patch.object(gpu, "_tiledStats", side_effect=stats),
                            patch.object(gpu, "_tiledSolve", side_effect=solve),
                            patch.object(gpu, "_bootScoreTile", side_effect=score),
                            patch.object(
                                gpu, "_superQ", side_effect=lambda D, q: kernels.superQ(q, y)
                            ),
                        ):
                            ll = gpu._bootSqpMap(D, p, q, p1, q1)
                        self.assertEqual(ll, np.dot(u, w))
                        self.assertEqual(tiles.call_count, (len(Q0) + n - 1) // n + 1)
                        np.testing.assert_allclose(q1, qr, atol=1e-15, rtol=1e-15)
                        np.testing.assert_array_equal(p, P0)
                        np.testing.assert_array_equal(q, Q0)
                        if not fixed:
                            np.testing.assert_allclose(p1, pr, atol=1e-15, rtol=1e-15)
                        self.assertEqual(blas.setMathMode.call_args_list[-1].args, (1, 7))

    def test_cuda_bootstrap_validation_and_history_reuse(self):
        D = {"fixed": False, "K": 3, "Z0": functions.zalState(np.empty((7, 3)), np.empty((5, 3)))}
        for u in (np.array([0, 2, 4], np.uint32), np.array([1, 6], np.uint32)):
            D["u"] = u
            gpu._bootHistory(D)
            self.assertEqual((D["Z"]["n"], D["Z"]["i"]), (0, 0))
            for key in ("up", "vp"):
                self.assertEqual(D["Z"][key].shape, (3, u.size, 3))
                self.assertTrue(D["Z"][key].flags.c_contiguous)
                self.assertTrue(np.shares_memory(D["Z"][key], D["Z0"][key]))
            D["Z"]["n"], D["Z"]["i"] = 3, 2

        X = packGenotypes(np.zeros((13, 9), np.uint8))
        P0, Q0 = np.full((13, 3), 0.4), np.full((9, 3), 1.0 / 3.0)
        rng = np.random.default_rng(1)
        with patch.object(gpu, "_loadCupy", side_effect=AssertionError("loaded CUDA")):
            with self.assertRaisesRegex(ValueError, "at least two"):
                gpu.bootRun(X, P0, Q0, None, rng, {"boot": 1})
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                gpu.bootRun(kernels.foldView(X, 0, 2, 7), P0, Q0, None, rng, {"boot": 2})
            with self.assertRaisesRegex(ValueError, "float64"):
                gpu.bootRun(X, P0.astype(np.float32), Q0, None, rng, {"boot": 2})

    def test_cuda_bootstrap_sqp_checks_scores_and_falls_back_to_em(self):
        cases = (
            ((np.nan,), False, -100.0, 0),
            ((-110.0,), True, -80.0, 4),
            ((-90.0, np.nan), False, -90.0, 1),
            ((-90.0, -80.0, -85.0), False, -80.0, 2),
            ((-90.0, -80.0, -70.0), False, -70.0, 3),
            ((-100.0, -100.0, -100.0), False, -100.0, 0),
        )
        for fixed in (False, True):
            for scores, rescue, want, accepted in cases:
                with self.subTest(fixed=fixed, scores=scores, rescue=rescue):
                    P0, Q0 = np.full((3, 2), 0.4), np.full((5, 2), 0.5)
                    D = {"cp": np, "fixed": fixed, "u": np.arange(3), "w": np.ones(3, np.uint32)}
                    for name in ("P", "P1", "P2"):
                        D[name] = P0.copy()
                    for name in ("Q", "Q1", "Q2"):
                        D[name] = Q0.copy()
                    D["Z"] = functions.zalState(P0[:0] if fixed else P0, Q0)
                    maps = 0
                    ls = iter(scores)

                    def state(p, q, j):
                        q[:] = [0.1 + j * 0.07, 0.9 - j * 0.07]
                        if p is not None and p.size:
                            p[:] = 0.4 + j * 0.03

                    def sqpMap(D, p, q, p1, q1):
                        nonlocal maps
                        maps += 1
                        state(p1, q1, maps)
                        return next(ls)

                    def zal(cp, p, q, p1, p2, q1, q2, Z, w=None):
                        np.testing.assert_array_equal(w, D["w"])
                        state(p1, q1, 3)
                        Z["n"], Z["i"] = 1, 1
                        return True

                    def em(D, L):
                        if rescue:
                            state(None if fixed else D["P"], D["Q"], 4)
                            return -80.0
                        return L

                    with (
                        patch.object(gpu, "_bootSqpMap", side_effect=sqpMap),
                        patch.object(gpu, "_bootScan", side_effect=lambda *_: next(ls)) as scan,
                        patch.object(gpu, "_zalExtrapolate", side_effect=zal),
                        patch.object(gpu, "_superQ"),
                        patch.object(gpu, "_bootEmStep", side_effect=em) as fallback,
                    ):
                        self.assertEqual(gpu._bootStep(D, -100.0), want)
                    self.assertEqual(maps + scan.call_count, len(scores))
                    self.assertEqual(fallback.call_count, int(accepted in (0, 4)))
                    pr, qr = P0.copy(), Q0.copy()
                    if accepted:
                        state(None if fixed else pr, qr, accepted)
                    np.testing.assert_array_equal(D["P"], pr)
                    np.testing.assert_array_equal(D["Q"], qr)
                    if accepted != 3:
                        self.assertEqual((D["Z"]["n"], D["Z"]["i"]), (0, 0))

    def test_cuda_bootstrap_retries_bounded_streaming_and_caches_modules(self):
        X = packGenotypes(np.zeros((13, 9), np.uint8))
        P0, Q0 = np.full((13, 3), 0.4), np.full((9, 3), 1.0 / 3.0)
        seen = []
        failed = False

        def allocate(shape, dtype):
            nonlocal failed
            if not failed and shape == X["data"].shape and np.dtype(dtype) == X["data"].dtype:
                failed = True
                raise MemoryError("resident data")
            return cudaEmpty(shape, dtype)

        def indices(n, dtype):
            seen.append(n)
            if n > 3:
                raise MemoryError("tile indices")
            return np.arange(n, dtype=dtype)

        cp, pool, _ = fakeCupy(
            1 << 30,
            2 << 30,
            empty=allocate,
            arange=indices,
            RawModule=lambda **kw: SimpleNamespace(get_function=lambda name: name),
        )
        del cp.cuda.Stream, cp.cuda.Event, cp.cuda.alloc_pinned_memory
        with (
            patch.dict(gpu._CUDA_MODULES, {}, clear=True),
            patch.object(gpu, "_auxKernels"),
            patch.object(gpu, "_tiledRows", return_value=4),
            patch.object(defaults, "GPU_BOOT_STAT_BYTES", 8 * 8 * (3 + 6)),
        ):
            D = gpu._bootBackend(cp, np, X, P0, Q0, None, {})
        self.assertNotIn("G", D)
        self.assertNotIn("s", D)
        self.assertEqual(seen, [13, 6, 3])
        self.assertEqual(D["B"].shape, (3, 3))
        self.assertEqual(D["H"].nbytes, D["B"].nbytes)
        self.assertEqual(pool.free_all_blocks.call_count, 3)
        self.assertEqual(D["tiled"]["qn"], 8)

        # Cache key includes trust radius and CuPy module identity
        X8 = packGenotypes(np.zeros((8, 6), np.uint8))
        P8, Q8 = np.full((8, 3), 0.4), np.full((6, 3), 1.0 / 3.0)
        compiles = []

        def rawModule(**kw):
            compiles.append(kw["code"])
            return SimpleNamespace(get_function=lambda name: name)

        cp1, _, _ = fakeCupy(1 << 30, 2 << 30, empty=cudaEmpty, RawModule=rawModule)
        cp2, _, _ = fakeCupy(1 << 30, 2 << 30, empty=cudaEmpty, RawModule=rawModule)
        with (
            patch.dict(gpu._CUDA_MODULES, {}, clear=True),
            patch.object(gpu, "_auxKernels"),
            patch.object(gpu, "_tiledRows", return_value=4),
        ):
            gpu._bootBackend(cp1, np, X8, P8, Q8, None, {})
            gpu._bootBackend(cp1, np, X8, P8, Q8, None, {})
            self.assertEqual(len(compiles), 1)
            with patch.object(defaults, "LIKELIHOOD_TRUST_RADIUS", 0.25):
                gpu._bootBackend(cp1, np, X8, P8, Q8, None, {})
            self.assertEqual(len(compiles), 2)
            gpu._bootBackend(cp2, np, X8, P8, Q8, None, {})
            self.assertEqual(len(compiles), 3)

    def test_cuda_bootstrap_async_tiles_and_mixed_fallback(self):
        X = np.arange(10, dtype=np.uint8)[:, None]
        u = np.array([0, 2, 3, 5, 7, 8, 9], np.uint32)
        cur = FakeStream()
        cp, _, _ = fakeCupy(4 << 30, 8 << 30, array_empty=True)
        cp.cuda.get_current_stream = lambda: cur
        D = {
            "cp": cp,
            "np": np,
            "u": u,
            "src": X,
            "chunk": 3,
            "B": cudaEmpty((3, 1), np.uint8),
            "H": np.empty((3, 1), np.uint8),
            "idx": np.arange(3, dtype=np.uint32),
        }
        gpu._prepareBootAsync(D)
        self.assertIn("B_pair", D)
        self.assertIn("H_pair", D)
        with patch.dict(os.environ, OMP_NUM_THREADS="2"):
            for _ in range(2):
                got = [(b, e, B[:, 0].copy(), s.copy()) for b, e, B, s in gpu._bootTiles(D)]
                self.assertEqual([(b, e) for b, e, _, _ in got], [(0, 3), (3, 6), (6, 7)])
                np.testing.assert_array_equal(
                    np.concatenate([x[2] for x in got]), u.astype(np.uint8)
                )
        self.assertGreater(cur.waits, 0)
        self.assertGreater(D["copy_stream"].waits, 0)

        # Mixed bootstrap steps retry in exact float64 before EM fallback
        P0, Q0 = np.full((3, 2), 0.4), np.full((5, 2), 0.5)
        D = {
            "cp": np,
            "fixed": False,
            "mixed": True,
            "u": np.arange(3),
            "w": np.ones(3, np.uint32),
            "Z": functions.zalState(P0, Q0),
        }
        for name in ("P", "P1", "P2"):
            D[name] = P0.copy()
        for name in ("Q", "Q1", "Q2"):
            D[name] = Q0.copy()
        seen = []

        def sqpMap(D, p, q, p1, q1, mixed=False):
            seen.append(mixed)
            q1[:] = [0.2, 0.8]
            p1[:] = 0.45
            return -110.0 if mixed else -90.0

        with (
            patch.object(gpu, "_bootSqpMap", side_effect=sqpMap),
            patch.object(gpu, "_bootScan", return_value=-85.0),
            patch.object(gpu, "_zalExtrapolate", return_value=True),
            patch.object(gpu, "_superQ"),
            patch.object(gpu, "_bootEmStep", side_effect=AssertionError("Unexpected EM")) as em,
        ):
            self.assertEqual(gpu._bootStep(D, -100.0), -85.0)
        self.assertEqual(seen, [True, False, False])
        self.assertFalse(D["mixed"])
        em.assert_not_called()

    def test_cuda_bootstrap_em_rescue_keeps_the_best_finite_proposal(self):
        cases = (
            ((np.nan,), 0, -100.0),
            ((-110.0, -105.0, -120.0), 0, -100.0),
            ((-90.0, np.nan), 1, -90.0),
            ((-90.0, -95.0), 1, -90.0),
            ((-90.0, -80.0, np.nan), 2, -80.0),
            ((-90.0, -80.0, -85.0), 2, -80.0),
            ((-90.0, -80.0, -70.0), 3, -70.0),
        )
        for fixed in (False, True):
            for scores, accepted, want in cases:
                with self.subTest(fixed=fixed, scores=scores):
                    D = {"cp": np, "fixed": fixed, "u": np.arange(2)}
                    for name in ("P", "P1", "P2", "Q", "Q1", "Q2"):
                        D[name] = np.zeros((2, 2))
                    vals, maps = iter(scores), 0

                    def scan(D, p, q, p1=None, q1=None):
                        nonlocal maps
                        if q1 is None:
                            return next(vals)
                        maps += 1
                        q1.fill(maps)
                        if p1 is not None:
                            p1.fill(maps)

                    def extrapolate(D, p, p1, p2, q, q1, q2):
                        q1.fill(3)
                        if p1 is not None:
                            p1.fill(3)

                    with (
                        patch.object(gpu, "_bootScan", side_effect=scan),
                        patch.object(gpu, "_bootQN", side_effect=extrapolate),
                    ):
                        self.assertEqual(gpu._bootEmStep(D, -100.0), want)
                    np.testing.assert_array_equal(D["Q"], accepted)
                    np.testing.assert_array_equal(D["P"], 0 if fixed else accepted)

    def test_cuda_weighted_maps_and_refits_match_cpu_when_available(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(918)
            for k in (2, 3, 8, 16, 128):
                m, n = max(37, 2 * k + 3), max(67, 2 * k + 5)
                Pk = rng.uniform(0.1, 0.9, (m, k))
                Qk = rng.dirichlet(np.ones(k), n)
                geno = rng.binomial(2, Pk @ Qk.T).astype(np.uint8)
                geno[::19, ::23] = 9
                geno[:, -1] = 9
                u, w = functions.bootWeights(m, 4, rng)
                while u.size < k:
                    u, w = functions.bootWeights(m, 4, rng)
                geno[u[-1]] = 9
                gl = calledToLikelihood(geno, 0.01)
                gl[u[0], :3] = [[0, 0, 1], [1, 0, 0], [1e-30, 1, 0]]
                gl[u[1], 5] = np.array([1, 0.05, 1], np.float32) / np.float32(2.05)
                for X in (packGenotypes(geno), kernels.likelihoodData(gl)):
                    nrm = max(1.0, kernels.stoppingCountWeighted(X, u, w))
                    for mode in ("joint", "fixed", "supervised"):
                        fixed = mode == "fixed"
                        y, q0 = None, Qk.copy()
                        if mode == "supervised":
                            y = np.zeros(n, np.uint8)
                            y[:3] = np.arange(3) % k + 1
                            kernels.superQ(q0, y)
                        p_ref, q_ref = Pk.copy(), q0.copy()
                        L_ref = bootstrapStep(X, p_ref, q_ref, u, w, fixed, y)
                        p1, q1, t = np.empty_like(Pk), np.empty_like(Qk), np.zeros_like(Qk)
                        if fixed:
                            kernels.stepBatchW(X, Pk, q0, t, u, w)
                        else:
                            kernels.batchW(X, Pk, p1, q0, t, u, w)
                        kernels.accelQ(q0, q1, t)
                        if y is not None:
                            kernels.superQ(q1, y)
                        ps, qs = None if fixed else Pk.copy(), np.empty_like(Qk)
                        S = functions.sqpState(Pk, q0, fixed=fixed)
                        functions.sqpMap(X, Pk, q0, ps, qs, S, y, u, w)
                        for stream in (False, True):
                            with self.subTest(
                                gl=kernels.isLikelihood(X), K=k, mode=mode, stream=stream
                            ):
                                run = {"fixed": fixed}
                                if stream:
                                    run["boot_bytes"] = 5 * X["data"][0].nbytes
                                D = gpu._bootBackend(cp, np, X, Pk, q0, y, run)
                                self.assertEqual("G" in D, not stream)
                                D["u"] = u
                                if "s" in D:
                                    D["s"][: len(u)].set(u)
                                D["w"][: len(u)].set(w)
                                p = D["P"][: len(u)]
                                p.set(Pk[u])
                                cp.copyto(D["Q"], D["Q0"])
                                if y is not None:
                                    gpu._superQ(D, D["Q1"])
                                    qy = cp.asnumpy(D["Q1"])[y > 0]
                                    np.testing.assert_allclose(qy, q0[y > 0], atol=1e-14, rtol=0)
                                out = None if fixed else D["P1"][: len(u)]
                                gpu._bootScan(D, p, D["Q"], out, D["Q1"])
                                np.testing.assert_allclose(
                                    cp.asnumpy(D["Q1"]), q1, atol=2e-12, rtol=2e-12
                                )
                                if not fixed:
                                    np.testing.assert_allclose(
                                        cp.asnumpy(out), p1[u], atol=2e-12, rtol=2e-12
                                    )
                                L0 = gpu._bootScan(D, p, D["Q"])
                                np.testing.assert_allclose(
                                    L0,
                                    kernels.loglikeWeighted(X, Pk, q0, u, w),
                                    atol=1e-9,
                                    rtol=2e-12,
                                )
                                W = D["tiled"]
                                qn = W["qn"]
                                for width in dict.fromkeys((qn, W["n"])):
                                    with self.subTest(width=width):
                                        W["qn"] = width
                                        L1 = gpu._bootSqpMap(D, p, D["Q"], out, D["Q1"])
                                        self.assertEqual(
                                            L1, gpu._bootScan(D, p if fixed else out, D["Q1"])
                                        )
                                        np.testing.assert_allclose(
                                            cp.asnumpy(D["Q1"]), qs, atol=5e-10, rtol=5e-9
                                        )
                                        if not fixed:
                                            np.testing.assert_allclose(
                                                cp.asnumpy(out), ps[u], atol=5e-10, rtol=5e-9
                                            )
                                W["qn"] = qn
                                L = gpu._bootStep(D, L0)
                                self.assertGreaterEqual(L, L0)
                                self.assertLessEqual(abs(L - L_ref) / nrm, 2e-9)
                                np.testing.assert_allclose(
                                    cp.asnumpy(p), p_ref[u], atol=2e-9, rtol=2e-8
                                )
                                np.testing.assert_allclose(
                                    cp.asnumpy(D["Q"]), q_ref, atol=2e-9, rtol=2e-8
                                )
                                if fixed:
                                    np.testing.assert_array_equal(cp.asnumpy(p), Pk[u])
                                if y is not None:
                                    np.testing.assert_array_equal(cp.asnumpy(D["Q"])[y > 0], qy)
                                del p, out, D

    def test_cuda_bootstrap_uncertainty_matches_cpu_when_available(self):
        with cudaSession():
            rng = np.random.default_rng(919)
            m, n, k = 41, 23, 3
            Pm, Qm = rng.uniform(0.1, 0.9, (m, k)), rng.dirichlet(np.ones(k), n)
            geno = rng.binomial(2, Pm @ Qm.T).astype(np.uint8)
            geno[::5, ::7] = 9
            gl = rng.dirichlet([0.3, 0.3, 0.3], (m, n)).astype(np.float32)
            gl[::5, ::7] = np.float32(1.0 / 3.0)
            y = np.zeros(n, np.uint8)
            y[:3] = [1, 2, 3]
            kernels.superQ(Qm, y)
            p0, q0 = Pm.copy(), Qm.copy()
            Pm.flags.writeable = Qm.flags.writeable = False
            for X in (packGenotypes(geno), kernels.likelihoodData(gl)):
                for fixed in (False, True):
                    for n_it in (3, 12):
                        run = {
                            "boot": 4,
                            "block": 5,
                            "fixed": fixed,
                            "boot_iter": n_it,
                            "chrom": ((0, 19), (19, m)),
                        }
                        with redirect_stdout(StringIO()):
                            ref = functions.bootRun(X, Pm, Qm, y, np.random.default_rng(920), run)
                        for stream in (False, True):
                            with self.subTest(
                                gl=kernels.isLikelihood(X),
                                fixed=fixed,
                                iterations=n_it,
                                stream=stream,
                            ):
                                cfg = {**run, "gpu": True}
                                if stream:
                                    cfg["boot_bytes"] = 7 * X["data"][0].nbytes
                                with redirect_stdout(StringIO()) as out:
                                    se = functions.bootRun(
                                        X, Pm, Qm, y, np.random.default_rng(920), cfg
                                    )
                                self.assertIn(
                                    "CUDA (streamed)" if stream else "CUDA (resident)",
                                    out.getvalue(),
                                )
                                np.testing.assert_allclose(
                                    se, ref, atol=2e-8, rtol=8 * np.finfo(np.float32).eps
                                )
                                np.testing.assert_array_equal(se[:3], 0)
                                np.testing.assert_array_equal(Pm, p0)
                                np.testing.assert_array_equal(Qm, q0)

    def test_cuda_bootstrap_mixed_and_async_match_exact_when_available(self):
        with cudaSession() as cp:
            rng = np.random.default_rng(921)
            m, n, k = 53, 47, 5
            Pm, Qm = rng.uniform(0.1, 0.9, (m, k)), rng.dirichlet(np.ones(k), n)
            geno = rng.binomial(2, Pm @ Qm.T).astype(np.uint8)
            geno[::11, ::13] = 9
            gl = rng.dirichlet([0.3, 0.3, 0.3], (m, n)).astype(np.float32)
            gl[::11, ::13] = np.float32(1.0 / 3.0)
            u, w = functions.bootWeights(m, 7, rng)
            for X in (packGenotypes(geno), kernels.likelihoodData(gl)):
                for fixed in (False, True):
                    for stream in (False, True):
                        with self.subTest(gl=kernels.isLikelihood(X), fixed=fixed, stream=stream):
                            run = {"fixed": fixed, "boot_mixed": True}
                            if stream:
                                run["boot_bytes"] = 7 * X["data"][0].nbytes
                            D = gpu._bootBackend(cp, np, X, Pm, Qm, None, run)
                            self.assertTrue(D["mixed"])
                            D["u"] = u
                            if "s" in D:
                                D["s"][: len(u)].set(u)
                            D["w"][: len(u)].set(w)
                            p = D["P"][: len(u)]
                            p.set(Pm[u])
                            cp.copyto(D["Q"], D["Q0"])
                            out = None if fixed else D["P1"][: len(u)]
                            L0 = gpu._bootScan(D, p, D["Q"])
                            gpu._bootSqpMap(D, p, D["Q"], out, D["Q1"], False)
                            q_ex = cp.asnumpy(D["Q1"]).copy()
                            p_ex = None if fixed else cp.asnumpy(out).copy()
                            L_mx = gpu._bootSqpMap(D, p, D["Q"], out, D["Q1"], True)
                            self.assertEqual(L_mx, gpu._bootScan(D, p if fixed else out, D["Q1"]))
                            np.testing.assert_allclose(
                                cp.asnumpy(D["Q1"]), q_ex, atol=5e-5, rtol=5e-5
                            )
                            if not fixed:
                                np.testing.assert_allclose(
                                    cp.asnumpy(out), p_ex, atol=5e-5, rtol=5e-5
                                )
                            L1 = gpu._bootStep(D, L0)
                            self.assertGreaterEqual(L1, L0)
                            del p, out, D

    def test_fixed_point_replicates_classify_as_converged_or_short_refit(self):
        # Exact K=1 fixed point classifies as converged (with tole) or short refit (without)
        rng = np.random.default_rng(2027)
        geno = rng.integers(0, 3, (24, 15), dtype=np.uint8)
        X = packGenotypes(geno)
        f = np.empty(24, dtype=np.float32)
        kernels.estimateFreq(X, f)
        P1 = np.clip(f[:, None].astype(np.float64), 1e-5, 1.0 - 1e-5)
        Q1 = np.ones((15, 1), dtype=np.float64)
        for cuda in (False, True):
            if cuda:
                ctx = cudaSession()
            else:
                from contextlib import nullcontext

                ctx = nullcontext()
            with ctx:
                for tole, want in ((None, "Short refit=2"), (1e-4, "Converged=2")):
                    with self.subTest(cuda=cuda, tole=tole), redirect_stdout(StringIO()):
                        logs = []
                        run = {
                            "boot": 2,
                            "block": 4,
                            "boot_iter": 3,
                            "boot_tole": tole,
                            "quiet": True,
                            "fixed": False,
                            "gpu": cuda,
                            "log": logs.append,
                        }
                        if cuda:
                            se = gpu.bootRun(X, P1, Q1, None, np.random.default_rng(11), run)
                        else:
                            se = functions.bootRun(X, P1, Q1, None, np.random.default_rng(11), run)
                        self.assertEqual(se.shape, Q1.shape)
                        self.assertTrue(np.all(np.isfinite(se)))
                        self.assertTrue(any(want in line for line in logs))
                        self.assertFalse(any("Stalled=" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
