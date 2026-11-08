"""Regression tests for bootstrap."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import (
    bootstrapStep,
    cudaEmpty,
    loadCupy,
    makeEmFixture,
    makeFixture,
    makeLikelihoodFixture,
    packGenotypes,
    writePlink,
)

from fastmixture2 import defaults, functions, gpu, kernels, sqp, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser

M, N, K, G0, P, Q, BLOCK = makeFixture()
G = packGenotypes(G0)


### Check bootstrap
class BootstrapTest(unittest.TestCase):
    def test_shared_bootstrap_loop_matches_materialized_variance(self):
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
                np.testing.assert_allclose(se, values.std(axis=0, ddof=1), atol=1e-15, rtol=1e-15)
        dev.asnumpy.assert_called_once()

    def test_bootstrap_reports_every_refit_and_completed_replicate(self):
        for stall in (False, True):
            out = StringIO()
            with (
                redirect_stdout(out),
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

    def test_bootstrap_dispatches_to_cuda(self):
        rng, run = np.random.default_rng(5), {"gpu": True, "boot": 2, "block": 17}
        with patch.object(gpu, "bootRun", return_value="CUDA") as call:
            self.assertEqual(functions.bootRun(G, P, Q, None, rng, run), "CUDA")
        call.assert_called_once_with(G, P, Q, None, rng, run)

    def test_bootstrap_validates_factors_before_allocating_refits(self):
        for kind in ("packed", "likelihood"):
            G, p, q, _ = makeEmFixture(kind, 31, 13, 3)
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
                                G,
                                a,
                                b,
                                y,
                                np.random.default_rng(5),
                                {"boot": 2, "block": 7, "gpu": device, "fixed": fixed},
                            )

    def test_bootstrap_controls_and_map_block_selection(self):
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
            block, chrom = utils.bootBlock(prefix, 101)
            self.assertEqual(block, 11)
            self.assertEqual(chrom, ((0, 51), (51, 101)))
            block, chrom = utils.bootBlock(prefix, 101, 7)
            self.assertEqual(block, 7)
            self.assertEqual(chrom, ((0, 51), (51, 101)))
            self.assertEqual(utils.bootBlock(None, 101, 7), (7, None))

            # Chromosomes without a usable map do not bias mapped SNP density
            prefix.with_suffix(".bim").write_text(
                "".join(f"1 rs{j} {j} {j + 1} A C\n" for j in range(51))
                + "".join(f"2 rs{j} 0 {j + 1} A C\n" for j in range(51, 101))
            )
            block, chrom = utils.bootBlock(prefix, 101)
            self.assertEqual(block, 11)
            self.assertEqual(chrom, ((0, 51), (51, 101)))

            weight = np.full(10, 99, dtype=np.uint32)
            rng = MagicMock()
            rng.integers.side_effect = lambda low, high, size, dtype: np.full(
                size, high - 1, dtype=dtype
            )
            u, w = functions.bootWeights(10, 4, rng, ((0, 5), (5, 10)), weight)
            np.testing.assert_array_equal(u, [1, 2, 3, 4, 6, 7, 8, 9])
            np.testing.assert_array_equal(w, [2, 1, 1, 1, 2, 1, 1, 1])
            self.assertEqual(int(np.sum(weight)), 10)
            self.assertEqual(int(np.sum(weight[:5])), 5)
            self.assertEqual(int(np.sum(weight[5:])), 5)

            prefix.with_suffix(".bim").write_text("1 rs1 0 1 A C\n2 rs2 0 2 A C\n1 rs3 1 3 A C\n")
            with self.assertRaisesRegex(ValueError, "chromosomes are not contiguous"):
                utils.bootBlock(prefix, 3, 1)

            args = parser.parse_args(
                ["--bfile", str(prefix), "-k", "3", "--bootstrap", "1", "--bootstrap-block", "5"]
            )
            try:
                app._validateArgs(args)
            except ValueError as err:
                self.assertIn("at least two replicates", str(err))
            else:
                raise AssertionError("Expected invalid bootstrap replicate count")

            args = parser.parse_args(["--beagle", str(root / "x.gz"), "-k", "3", "--bootstrap"])
            try:
                app._validateArgs(args)
            except ValueError as err:
                self.assertEqual(str(err), "Beagle bootstrap requires --bootstrap-block in SNPs")
            else:
                raise AssertionError("Expected missing Beagle bootstrap block")

    def test_bootstrap_cli_refit_budget_and_tolerance_controls(self):
        parser = buildParser()
        base = ["--bfile", "panel", "-k", "3"]
        args = parser.parse_args(
            base + ["--bootstrap", "2", "--bootstrap-iter", "7", "--bootstrap-tole", "1e-6"]
        )
        with patch.object(app.os.path, "isfile", return_value=True):
            app._validateArgs(args)
        self.assertEqual(args.bootstrap_iter, 7)
        self.assertEqual(args.bootstrap_tole, 1e-6)
        for opts, msg in (
            (["--bootstrap-iter", "7"], "require --bootstrap"),
            (["--bootstrap-tole", "1e-6"], "require --bootstrap"),
            (["--bootstrap", "2", "--bootstrap-iter", "0"], "iteration"),
            (["--bootstrap", "2", "--bootstrap-tole", "-1"], "tolerance"),
            (["--bootstrap", "2", "--bootstrap-tole", "nan"], "tolerance"),
        ):
            with self.subTest(options=opts), self.assertRaisesRegex(ValueError, msg):
                app._validateArgs(parser.parse_args(base + opts))

    def test_bootstrap_loop_uses_optional_informative_tolerance_and_iteration_budget(self):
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

    def test_weighted_stopping_counts_exclude_missing_and_uniform_entries(self):
        called = np.array([[0, 9, 2, 1], [9, 9, 9, 9], [1, 0, 9, 2]], np.uint8)
        u, w = np.arange(3, dtype=np.uint32), np.array([2, 7, 3], np.uint32)
        self.assertEqual(kernels.stoppingCountWeighted(packGenotypes(called), u, w), 15.0)
        L = np.full((4, 4, 3), np.float32(1 / 3), np.float32)
        L[0, :2] = [0.8, 0.1, 0.1]
        L[2] = [0.1, 0.8, 0.1]
        G = kernels.likelihoodData(L)
        self.assertEqual(kernels.stoppingCountWeighted(G, u, w), 16.0)
        ue, we = np.arange(4, dtype=np.uint32), np.append(w, np.uint32(100)).astype(np.uint32)
        self.assertEqual(kernels.stoppingCountWeighted(G, ue, we), 16.0)

    def test_bootstrap_stall_is_not_reported_as_tolerance_convergence(self):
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
            self.assertTrue(np.all(np.isfinite(se)))
            self.assertTrue(np.all(se >= 0.0))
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
        rng = np.random.default_rng(211)
        u, w = functions.bootWeights(M, 17, rng)
        s = np.repeat(u, w)
        idx = np.arange(M, dtype=np.uint32)
        one = np.ones(M, dtype=np.uint32)
        dup = packGenotypes(G0[s])
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                p, q = P.copy(), Q.copy()
                p_exp, q_exp = P[s].copy(), Q.copy()
                L = bootstrapStep(G, p, q, u, w, fixed)
                L_exp = bootstrapStep(dup, p_exp, q_exp, idx, one, fixed)
                np.testing.assert_allclose(p[s], p_exp, atol=2e-13, rtol=2e-13)
                np.testing.assert_allclose(q, q_exp, atol=1e-12, rtol=2e-13)
                np.testing.assert_allclose(L, L_exp, atol=1e-10, rtol=2e-13)
                if fixed:
                    np.testing.assert_array_equal(p, P)

    def test_weighted_sqp_maps_match_repeated_markers_with_readonly_storage(self):
        u = np.array([0, 2, 3, 5, 8, 10, 13, 19, 21, 25, 31, 36], np.uint32)
        w = np.array([1, 3, 0, 2, 4, 0, 1, 2, 1, 3, 2, 1], np.uint32)
        s = np.repeat(u, w)
        for k in (3, 8, 64):
            for kind in ("packed", "likelihood"):
                for mode in ("joint", "fixed", "supervised"):
                    with self.subTest(K=k, kind=kind, mode=mode):
                        G, P, Q, _ = makeEmFixture(kind, 37, 67, k)
                        data = G["data"]
                        data.flags.writeable = False
                        if kind == "packed":
                            X = kernels.packedGenotypes(data[s].copy(), Q.shape[0])
                        else:
                            X = kernels.likelihoodData(data[s].copy())
                        y = None
                        if mode == "supervised":
                            y = np.zeros(Q.shape[0], np.uint8)
                            y[:3] = [1, 2, 3]
                            kernels.superQ(Q, y)
                        fixed = mode == "fixed"
                        p, pr = (None, None) if fixed else (P.copy(), P[s].copy())
                        q, qr = np.full_like(Q, np.nan), np.empty_like(Q)
                        if fixed:
                            P.flags.writeable = False
                        S = functions.sqpState(P, Q, 7, 6, fixed=fixed)
                        Sr = functions.sqpState(P[s].copy(), Q, s.size, 6, fixed=fixed)
                        functions.sqpMap(G, P, Q, p, q, S, y, u, w)
                        functions.sqpMap(X, P[s].copy(), Q, None, qr, Sr, y)
                        np.testing.assert_allclose(q, qr, atol=2e-10, rtol=2e-9)
                        if fixed:
                            self.assertFalse(P.flags.writeable)
                        else:
                            # Compare P solves at the same Q near simplex boundaries
                            gl = kernels.isLikelihood(X)
                            g = np.empty((0, 0), np.uint8) if gl else X["data"]
                            L = X["data"] if gl else np.empty((0, 0, 3), np.float32)
                            with Sr["blas"][0].limit(limits=1, user_api="blas"):
                                sqp.updateBlas(
                                    g,
                                    L,
                                    P[s].copy(),
                                    q,
                                    pr,
                                    Sr["hp"],
                                    Sr["gp"],
                                    Sr["B"],
                                    Sr["blas"][1],
                                    False,
                                    gl,
                                    Q.shape[0],
                                    radius=defaults.LIKELIHOOD_TRUST_RADIUS,
                                )
                            np.testing.assert_allclose(p[s], pr, atol=2e-10, rtol=2e-9)
                            keep = np.ones(P.shape[0], bool)
                            keep[u[w > 0]] = False
                            np.testing.assert_array_equal(p[keep], P[keep])
                        if y is not None:
                            np.testing.assert_array_equal(q[y > 0], Q[y > 0])

    def test_weighted_zal_products_and_proposals_match_repeated_markers(self):
        rng = np.random.default_rng(214)
        m, n, k = 13, 7, 3
        w = np.array([0, 1, 3, 0, 2, 1, 4, 0, 1, 2, 1, 0, 3], np.uint32)
        s = np.repeat(np.arange(m), w)
        Q = rng.dirichlet(np.ones(k), n)
        Q1 = rng.dirichlet(np.ones(k), n)
        Q2 = rng.dirichlet(np.ones(k), n)
        for fixed in (False, True):
            P = rng.uniform(0.2, 0.8, (0 if fixed else m, k))
            P1 = P + rng.normal(0.0, 0.01, P.shape)
            P2 = P1 + rng.normal(0.0, 0.01, P.shape)
            Z = functions.zalState(P, Q)
            Zr = functions.zalState(P if fixed else P[s].copy(), Q)
            for j in range(3):
                with self.subTest(fixed=fixed, depth=j + 1):
                    p1, p2, q1, q2 = P1.copy(), P2.copy(), Q1.copy(), Q2.copy()
                    pr1 = p1.copy() if fixed else p1[s].copy()
                    pr2 = p2.copy() if fixed else p2[s].copy()
                    qr1, qr2 = q1.copy(), q2.copy()
                    ok = functions._zalExtrapolate(P, Q, p1, p2, q1, q2, Z, w=w)
                    ref = functions._zalExtrapolate(
                        P if fixed else P[s].copy(), Q, pr1, pr2, qr1, qr2, Zr
                    )
                    self.assertEqual(ok, ref)

                    # Duplicate histories amplify float32 correction rounding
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

    def test_weighted_zal_skips_unused_parameters_and_corrections(self):
        rng = np.random.default_rng(213)
        X = rng.uniform(0.2, 0.8, (7, 3))
        X1, X2 = X + 0.01, X + 0.025
        w = np.array([0, 1, 3, 0, 2, 0, 1], np.uint32)
        X1[w == 0], X2[w == 0] = np.nan, np.nan
        u, v = np.full(X.shape, np.nan, np.float32), np.full(X.shape, np.nan, np.float32)
        kernels.zalInsert(X, X1, X2, u, v, w)
        np.testing.assert_array_equal(u[w == 0], 0)
        np.testing.assert_array_equal(v[w == 0], 0)
        np.testing.assert_array_equal(u[w > 0], (X1[w > 0] - X[w > 0]).astype(np.float32))
        np.testing.assert_array_equal(v[w > 0], (X2[w > 0] - X1[w > 0]).astype(np.float32))
        V = rng.normal(0.0, 0.01, (3, *X.shape)).astype(np.float32)
        V[:, w == 0] = np.nan
        a = np.array([0.1, -0.2, 0.3], np.float32)
        expected = X.copy()
        expected[w > 0] -= np.einsum("i,ijk->jk", a, V[:, w > 0], optimize=False)
        out = X.copy()
        functions._zalCorrect(out, V, a, w=w)
        np.testing.assert_allclose(out[w > 0], expected[w > 0], atol=1e-9, rtol=0)
        np.testing.assert_array_equal(out[w == 0], X[w == 0])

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
                        # Replay native states to isolate stopping from parallel reductions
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
        with redirect_stdout(StringIO()):
            se = functions.bootRun(G, p, q, None, np.random.default_rng(223), run)
        np.testing.assert_array_equal(p, P)
        np.testing.assert_array_equal(q, Q)
        np.testing.assert_allclose(se, 0.0, atol=1e-13, rtol=0)

        fixed = {**run, "fixed": True}
        with redirect_stdout(StringIO()):
            se = functions.bootRun(G, p, q, None, np.random.default_rng(227), fixed)
        np.testing.assert_array_equal(p, P)
        np.testing.assert_array_equal(q, Q)
        np.testing.assert_allclose(se, 0.0, atol=1e-13, rtol=0)

    def test_weighted_likelihood_matches_repeated_markers(self):
        called, G, P, Q = makeLikelihoodFixture(M=37, N=13)
        called[0, 0] = 9
        u, w = functions.bootWeights(37, 7, np.random.default_rng(8431))
        s = np.repeat(u, w)
        for data in (packGenotypes(called), G):
            with self.subTest(likelihood=kernels.isLikelihood(data), packed=kernels.isPacked(data)):
                dup = (
                    kernels.likelihoodData(G["data"][s].copy())
                    if data is G
                    else packGenotypes(called[s].copy())
                )
                L_ref = kernels.loglikeMissing(dup, P[s].copy(), Q)
                self.assertAlmostEqual(kernels.loglikeWeighted(data, P, Q, u, w), L_ref, places=9)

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
                    P, Q = np.full((7, 2), 0.4), np.full((5, 2), 0.5)
                    p, q = P.copy(), Q.copy()
                    p1, p2 = (None, None) if fixed else (P.copy(), P.copy())
                    q1, q2 = np.empty_like(Q), np.empty_like(Q)
                    Z = functions.zalState(P[:0] if fixed else P, Q)
                    Z["w"] = np.zeros(P.shape[0], np.uint32)
                    Z["w"][u] = w
                    maps = 0

                    def state(p, q, j):
                        q[:] = [0.1 + j * 0.07, 0.9 - j * 0.07]
                        if p is not None and p.size:
                            p[u] = 0.4 + j * 0.03

                    def sqp_map(G, p, q, po, qo, S, y, markers, weights):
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
                        patch.object(functions, "sqpMap", side_effect=sqp_map),
                        patch.object(functions, "_zalExtrapolate", side_effect=zal),
                        patch.object(kernels, "loglikeWeighted", side_effect=scores) as score,
                        patch.object(functions, "_bootstrapEmStep", side_effect=em) as fallback,
                    ):
                        L = functions._bootstrapStep(
                            np.zeros((7, 5), np.uint8),
                            p,
                            q,
                            np.zeros_like(Q),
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
                        qr, pr = Q.copy(), P.copy()
                        state(None if fixed else pr, qr, accepted)
                        np.testing.assert_allclose(q, qr, atol=0, rtol=0)
                        np.testing.assert_allclose(p, pr, atol=0, rtol=0)
                    else:
                        np.testing.assert_array_equal(q, Q)
                        np.testing.assert_array_equal(p, P)
                    if accepted != 3:
                        self.assertEqual((Z["n"], Z["i"]), (0, 0))

    def test_bootstrap_em_rescue_rejects_unsafe_acceleration_and_retains_unused_rows(self):
        called, G, P, Q = makeLikelihoodFixture(M=37, N=13)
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
                    p, q = P.copy(), Q.copy()
                    S = {}
                    p1, p2, q1, q2 = (
                        np.empty_like(P),
                        np.empty_like(P),
                        np.empty_like(Q),
                        np.empty_like(Q),
                    )
                    with patch.object(kernels, "loglikeWeighted", side_effect=scores):
                        L = functions._bootstrapEmStep(
                            G, p, q, np.zeros_like(Q), p1, p2, q1, q2, u, w, None, -100.0, S, fixed
                        )
                    np.testing.assert_array_equal(p[1::2], P[1::2])
                    if not np.isfinite(scores[0]) or scores[0] < -100:
                        self.assertEqual(L, -100.0)
                        self.assertEqual(
                            S["status"],
                            "numerical failure"
                            if not np.isfinite(scores[0])
                            else "stalled optimization",
                        )
                        np.testing.assert_array_equal(p, P)
                        np.testing.assert_array_equal(q, Q)
                    elif len(scores) == 3:
                        self.assertEqual(L, -80.0)
                        self.assertEqual(S["status"], "accepted")
                        np.testing.assert_array_equal(q, q2)
                        np.testing.assert_array_equal(p[u], P[u] if fixed else p2[u])
                    else:
                        self.assertEqual(L, -90.0)
                        self.assertEqual(S["status"], "accepted")
                        np.testing.assert_array_equal(q, q1)
                        np.testing.assert_array_equal(p[u], P[u] if fixed else p1[u])

    def test_three_iteration_bootstrap_against_long_and_converged_refits(self):
        rng = np.random.default_rng(8521)
        M, N = 200, 12
        P = np.tile([0.05, 0.95], (M, 1))
        P[::2] = P[::2, ::-1]
        Q = np.column_stack((np.linspace(0.2, 0.8, N), np.linspace(0.8, 0.2, N)))
        called = rng.binomial(2, P @ Q.T).astype(np.uint8)
        orient = called.copy()
        orient[::2] = 2 - orient[::2]

        # Mirrored fixed frequencies give an analytic binomial MLE
        def optimum(dosage):
            q = np.clip((0.95 - dosage / 2) / 0.9, 1e-5, 1 - 1e-5)
            return np.column_stack((q, 1 - q))

        Q = optimum(orient.mean(axis=0))
        B, seed = 12, 8531
        rng = np.random.default_rng(seed)
        q_ref = []
        for _ in range(B):
            u, w = functions.bootWeights(M, 11, rng)
            q_ref.append(optimum(np.average(orient[u], axis=0, weights=w)))
        se_ref = np.std(q_ref, axis=0, ddof=1)
        L = np.zeros((*called.shape, 3), np.float32)
        np.put_along_axis(L, called[..., None], 1.0, axis=2)
        for data in (packGenotypes(called), kernels.likelihoodData(L)):
            with self.subTest(likelihood=kernels.isLikelihood(data), packed=kernels.isPacked(data)):
                se = {}
                for n_it in (3, 30, 300):
                    run = {"boot": B, "block": 11, "fixed": True, "boot_iter": n_it}
                    if n_it == 300:
                        run["boot_tole"] = 1e-11
                    with redirect_stdout(StringIO()):
                        se[n_it] = functions.bootRun(
                            data, P, Q, None, np.random.default_rng(seed), run
                        )
                np.testing.assert_allclose(se[3], se_ref, atol=1e-5, rtol=2e-3)
                for n_it in (30, 300):
                    np.testing.assert_allclose(se[n_it], se_ref, atol=1e-7, rtol=1e-6)


### Check weighted maps, safeguards and online CUDA uncertainty
class CudaBootstrapTest(unittest.TestCase):
    def test_cuda_bootstrap_sqp_cache_and_streamed_offsets(self):
        class Array(np.ndarray):
            def set(self, value):
                self[:] = value

        u = np.array([1, 3, 4, 7, 9], np.uint32)
        w = np.array([2, 3, 1, 4, 2], np.uint32)
        P = np.full((u.size, 2), 0.4)
        Q = np.array([[0.3, 0.7], [0.6, 0.4], [0.4, 0.6], [0.7, 0.3], [0.2, 0.8]])
        y = np.array([1, 0, 0, 0, 0], np.uint8)
        qr = Q + np.dot(u, w) * np.array([1e-5, 2e-5])
        qr /= qr.sum(axis=1, keepdims=True)
        kernels.superQ(qr, y)
        pr = P + u[:, None] * qr.sum(axis=0) * 1e-4
        G = np.arange(10, dtype=np.uint8)[:, None]
        for cached in (False, True):
            for stream in (False, True):
                for fixed in (False, True):
                    with self.subTest(cache=cached, stream=stream, fixed=fixed):
                        blas = SimpleNamespace(
                            getMathMode=lambda _h: 7, setMathMode=MagicMock(), CUBLAS_DEFAULT_MATH=0
                        )
                        cuda = SimpleNamespace(
                            cublas=blas,
                            device=SimpleNamespace(get_cublas_handle=lambda: 1),
                            get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
                        )
                        D = {
                            "cp": SimpleNamespace(cuda=cuda),
                            "np": np,
                            "u": u,
                            "w": w,
                            "N": Q.shape[0],
                            "K": 2,
                            "fixed": fixed,
                            "gq": np.empty_like(Q) if cached else None,
                            "hq": np.empty((Q.shape[0], 3)) if cached else None,
                            "tiled": {"m": 2, "n": 2, "g": np.empty((2, 2)), "h": np.empty((2, 3))},
                        }
                        if stream:
                            D.update(
                                src=G,
                                chunk=3,
                                H=np.empty((3, 1), np.uint8),
                                B=np.empty((3, 1), np.uint8).view(Array),
                                idx=np.arange(3, dtype=np.uint32),
                            )
                        else:
                            D.update(G=G, s=u)
                        p, q = P.copy(), Q.copy()
                        p1, q1 = None if fixed else np.empty_like(P), np.full_like(Q, np.nan)

                        def stats(D, G, p, q, m0, n0, g, h, side, mixed, rows, counts):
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

                        with (
                            patch.object(gpu, "_tiledStats", side_effect=stats),
                            patch.object(gpu, "_tiledSolve", side_effect=solve),
                            patch.object(
                                gpu, "_superQ", side_effect=lambda D, q: kernels.superQ(q, y)
                            ),
                        ):
                            gpu._bootSqpMap(D, p, q, p1, q1)
                        np.testing.assert_allclose(q1, qr, atol=1e-15, rtol=1e-15)
                        np.testing.assert_array_equal(p, P)
                        np.testing.assert_array_equal(q, Q)
                        if not fixed:
                            np.testing.assert_allclose(p1, pr, atol=1e-15, rtol=1e-15)
                        self.assertEqual(blas.setMathMode.call_args_list[-1].args, (1, 7))

    def test_cuda_bootstrap_history_reuses_contiguous_storage_and_resets_each_draw(self):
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
                    P, Q = np.full((3, 2), 0.4), np.full((5, 2), 0.5)
                    D = {"cp": np, "fixed": fixed, "u": np.arange(3), "w": np.ones(3, np.uint32)}
                    for name in ("P", "P1", "P2"):
                        D[name] = P.copy()
                    for name in ("Q", "Q1", "Q2"):
                        D[name] = Q.copy()
                    D["Z"] = functions.zalState(P[:0] if fixed else P, Q)
                    maps = 0

                    def state(p, q, j):
                        q[:] = [0.1 + j * 0.07, 0.9 - j * 0.07]
                        if p is not None and p.size:
                            p[:] = 0.4 + j * 0.03

                    def sqp_map(D, p, q, p1, q1):
                        nonlocal maps
                        maps += 1
                        state(p1, q1, maps)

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
                        patch.object(gpu, "_bootSqpMap", side_effect=sqp_map),
                        patch.object(gpu, "_bootScan", side_effect=scores) as scan,
                        patch.object(gpu, "_zalExtrapolate", side_effect=zal),
                        patch.object(gpu, "_superQ"),
                        patch.object(gpu, "_bootEmStep", side_effect=em) as fallback,
                    ):
                        self.assertEqual(gpu._bootStep(D, -100.0), want)
                    self.assertEqual(scan.call_count, len(scores))
                    self.assertEqual(fallback.call_count, int(accepted in (0, 4)))
                    pr, qr = P.copy(), Q.copy()
                    if accepted:
                        state(None if fixed else pr, qr, accepted)
                    np.testing.assert_array_equal(D["P"], pr)
                    np.testing.assert_array_equal(D["Q"], qr)
                    if accepted != 3:
                        self.assertEqual((D["Z"]["n"], D["Z"]["i"]), (0, 0))

    def test_cuda_bootstrap_retries_bounded_streaming_after_oom(self):
        G = packGenotypes(np.zeros((13, 9), np.uint8))
        P, Q = np.full((13, 3), 0.4), np.full((9, 3), 1.0 / 3.0)
        pool = SimpleNamespace(free_all_blocks=MagicMock())
        cuda = SimpleNamespace(
            Device=lambda: SimpleNamespace(id=0),
            runtime=SimpleNamespace(memGetInfo=lambda: (1 << 30, 2 << 30)),
            memory=SimpleNamespace(OutOfMemoryError=MemoryError),
        )
        seen = []
        failed = False

        def allocate(shape, dtype):
            nonlocal failed
            if not failed and shape == G["data"].shape and np.dtype(dtype) == G["data"].dtype:
                failed = True
                raise MemoryError("resident data")
            return cudaEmpty(shape, dtype)

        def indices(n, dtype):
            seen.append(n)
            if n > 3:
                raise MemoryError("tile indices")
            return np.arange(n, dtype=dtype)

        cp = SimpleNamespace(
            cuda=cuda,
            empty=allocate,
            empty_like=np.empty_like,
            zeros_like=np.zeros_like,
            asarray=np.asarray,
            arange=indices,
            uint32=np.uint32,
            float32=np.float32,
            float64=np.float64,
            get_default_memory_pool=lambda: pool,
            RawModule=lambda **kw: SimpleNamespace(get_function=lambda name: name),
        )
        with patch.dict(gpu._CUDA_MODULES, {}, clear=True), patch.object(gpu, "_auxKernels"):
            D = gpu._bootBackend(cp, np, G, P, Q, None, {})
        self.assertNotIn("G", D)
        self.assertNotIn("s", D)
        self.assertEqual(seen, [13, 6, 3])
        self.assertEqual(D["B"].shape, (3, 3))
        self.assertEqual(D["H"].nbytes, D["B"].nbytes)
        self.assertEqual(pool.free_all_blocks.call_count, 3)

    def test_cuda_bootstrap_validates_before_loading_cupy(self):
        G = packGenotypes(np.zeros((13, 9), np.uint8))
        P, Q = np.full((13, 3), 0.4), np.full((9, 3), 1.0 / 3.0)
        rng = np.random.default_rng(1)
        with patch.object(gpu, "_loadCupy", side_effect=AssertionError("loaded CUDA")):
            with self.assertRaisesRegex(ValueError, "at least two"):
                gpu.bootRun(G, P, Q, None, rng, {"boot": 1})
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                gpu.bootRun(kernels.foldView(G, 0, 2, 7), P, Q, None, rng, {"boot": 2})
            with self.assertRaisesRegex(ValueError, "float64"):
                gpu.bootRun(G, P.astype(np.float32), Q, None, rng, {"boot": 2})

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
        cp = loadCupy()
        rng = np.random.default_rng(918)
        for K in (2, 3, 8, 16, 128):
            M, N = max(37, 2 * K + 3), max(67, 2 * K + 5)
            P = rng.uniform(0.1, 0.9, (M, K))
            Q = rng.dirichlet(np.ones(K), N)
            geno = rng.binomial(2, P @ Q.T).astype(np.uint8)
            geno[::19, ::23] = 9
            geno[:, -1] = 9
            u, w = functions.bootWeights(M, 4, rng)
            while u.size < K:
                u, w = functions.bootWeights(M, 4, rng)
            geno[u[-1]] = 9
            gl = np.full((M, N, 3), 0.01, np.float32)
            for a in range(3):
                gl[:, :, a][geno == a] = 0.98
            gl[geno == 9] = np.float32(1 / 3)
            gl[u[0], :3] = [[0, 0, 1], [1, 0, 0], [1e-30, 1, 0]]
            gl[u[1], 5] = np.array([1, 0.05, 1], np.float32) / np.float32(2.05)
            for G in (packGenotypes(geno), kernels.likelihoodData(gl)):
                nrm = max(1.0, kernels.stoppingCountWeighted(G, u, w))
                for mode in ("joint", "fixed", "supervised"):
                    fixed = mode == "fixed"
                    y, q0 = None, Q.copy()
                    if mode == "supervised":
                        y = np.zeros(N, np.uint8)
                        y[:3] = np.arange(3) % K + 1
                        kernels.superQ(q0, y)
                    p_ref, q_ref = P.copy(), q0.copy()
                    L_ref = bootstrapStep(G, p_ref, q_ref, u, w, fixed, y)
                    p1, q1, t = np.empty_like(P), np.empty_like(Q), np.zeros_like(Q)
                    if fixed:
                        kernels.stepBatchW(G, P, q0, t, u, w)
                    else:
                        kernels.batchW(G, P, p1, q0, t, u, w)
                    kernels.accelQ(q0, q1, t)
                    if y is not None:
                        kernels.superQ(q1, y)
                    ps, qs = None if fixed else P.copy(), np.empty_like(Q)
                    S = functions.sqpState(P, q0, fixed=fixed)
                    functions.sqpMap(G, P, q0, ps, qs, S, y, u, w)
                    for stream in (False, True):
                        with self.subTest(
                            gl=kernels.isLikelihood(G), K=K, mode=mode, stream=stream
                        ):
                            run = {"fixed": fixed}
                            if stream:
                                run["boot_bytes"] = 5 * G["data"][0].nbytes
                            D = gpu._bootBackend(cp, np, G, P, q0, y, run)
                            self.assertEqual("G" in D, not stream)
                            D["u"] = u
                            if "s" in D:
                                D["s"][: len(u)].set(u)
                            D["w"][: len(u)].set(w)
                            p = D["P"][: len(u)]
                            p.set(P[u])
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
                                L0, kernels.loglikeWeighted(G, P, q0, u, w), atol=1e-9, rtol=2e-12
                            )
                            gq, hq = D["gq"], D["hq"]
                            for cached in (True, False):
                                with self.subTest(cache=cached):
                                    if not cached:
                                        D["gq"] = D["hq"] = None
                                    gpu._bootSqpMap(D, p, D["Q"], out, D["Q1"])
                                    np.testing.assert_allclose(
                                        cp.asnumpy(D["Q1"]), qs, atol=5e-10, rtol=5e-9
                                    )
                                    if not fixed:
                                        np.testing.assert_allclose(
                                            cp.asnumpy(out), ps[u], atol=5e-10, rtol=5e-9
                                        )
                            D["gq"], D["hq"] = gq, hq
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
                                np.testing.assert_array_equal(cp.asnumpy(p), P[u])
                            if y is not None:
                                np.testing.assert_array_equal(cp.asnumpy(D["Q"])[y > 0], qy)
                            del p, out, D
        gpu._releaseCuda(cp)

    def test_cuda_bootstrap_uncertainty_matches_cpu_when_available(self):
        cp = loadCupy()
        rng = np.random.default_rng(919)
        M, N, K = 41, 23, 3
        P, Q = rng.uniform(0.1, 0.9, (M, K)), rng.dirichlet(np.ones(K), N)
        geno = rng.binomial(2, P @ Q.T).astype(np.uint8)
        geno[::5, ::7] = 9
        gl = rng.dirichlet([0.3, 0.3, 0.3], (M, N)).astype(np.float32)
        gl[::5, ::7] = np.float32(1.0 / 3.0)
        y = np.zeros(N, np.uint8)
        y[:3] = [1, 2, 3]
        kernels.superQ(Q, y)
        p0, q0 = P.copy(), Q.copy()
        P.flags.writeable = Q.flags.writeable = False
        for G in (packGenotypes(geno), kernels.likelihoodData(gl)):
            for fixed in (False, True):
                for n_it in (3, 12):
                    run = {
                        "boot": 4,
                        "block": 5,
                        "fixed": fixed,
                        "boot_iter": n_it,
                        "chrom": ((0, 19), (19, M)),
                    }
                    with redirect_stdout(StringIO()):
                        ref = functions.bootRun(G, P, Q, y, np.random.default_rng(920), run)
                    for stream in (False, True):
                        with self.subTest(
                            gl=kernels.isLikelihood(G), fixed=fixed, iterations=n_it, stream=stream
                        ):
                            cfg = {**run, "gpu": True}
                            if stream:
                                cfg["boot_bytes"] = 7 * G["data"][0].nbytes
                            with redirect_stdout(StringIO()) as out:
                                se = functions.bootRun(G, P, Q, y, np.random.default_rng(920), cfg)
                            self.assertIn(
                                "CUDA (streamed)" if stream else "CUDA (resident)", out.getvalue()
                            )

                            # FP32 ZAL can differ when the CPU lacks fused multiply-add.
                            np.testing.assert_allclose(
                                se, ref, atol=2e-8, rtol=8 * np.finfo(np.float32).eps
                            )
                            np.testing.assert_array_equal(se[:3], 0)
                            np.testing.assert_array_equal(P, p0)
                            np.testing.assert_array_equal(Q, q0)
        gpu._releaseCuda(cp)


if __name__ == "__main__":
    unittest.main()
