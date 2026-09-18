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
from helpers import bootstrapStep, makeFixture, packGenotypes, writePlink

from fastmixture2 import fastmixture2 as app
from fastmixture2 import functions, gpu, utils
from fastmixture2.main import buildParser

M, N, K, G, P, Q, BLOCK = makeFixture()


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
            app._validateArgs(args, False)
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
                app._validateArgs(args, False)
            except ValueError as err:
                self.assertIn("at least two replicates", str(err))
            else:
                raise AssertionError("Expected invalid bootstrap replicate count")

            args = parser.parse_args(["--beagle", str(root / "x.gz"), "-k", "3", "--bootstrap"])
            try:
                app._validateArgs(args, False)
            except ValueError as err:
                self.assertEqual(str(err), "Beagle bootstrap requires --bootstrap-block in SNPs")
            else:
                raise AssertionError("Expected missing Beagle bootstrap block")

    def test_bootstrap_cli_writes_annotated_standard_errors(self):
        geno = G[:80, :40]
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
            self.assertIn(f"Saved Q standard errors as {qth}", console.getvalue())
            log = Path(f"{out}.K3.s42.log").read_text()
            self.assertIn("\tBootstrap uncertainty: 2 moving-block replicates\n", log)
            self.assertIn("SNP blocks | 1 chromosomes | 3 warm refit iterations | CPU", log)
            self.assertIn(f"\tQ standard errors: {qth}\n", log)

    def test_weighted_bootstrap_map_matches_materialized_markers(self):
        rng = np.random.default_rng(211)
        u, w = functions.bootWeights(M, 17, rng)
        s = np.repeat(u, w)
        idx = np.arange(M, dtype=np.uint32)
        one = np.ones(M, dtype=np.uint32)
        for geno in (G, packGenotypes(G)):
            dup = G[s] if geno is G else packGenotypes(G[s])
            for fixed in (False, True):
                with self.subTest(packed=geno is not G, fixed=fixed):
                    p, q = P.copy(), Q.copy()
                    p_exp, q_exp = P[s].copy(), Q.copy()
                    L = bootstrapStep(geno, p, q, u, w, fixed)
                    L_exp = bootstrapStep(dup, p_exp, q_exp, idx, one, fixed)
                    np.testing.assert_allclose(p[s], p_exp, atol=2e-13, rtol=2e-13)
                    np.testing.assert_allclose(q, q_exp, atol=1e-12, rtol=2e-13)
                    np.testing.assert_allclose(L, L_exp, atol=1e-10, rtol=2e-13)
                    if fixed:
                        np.testing.assert_array_equal(p, P)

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
        run = {"boot": 3, "block": M, "log": [].append}
        with redirect_stdout(StringIO()):
            se = functions.bootRun(G, p, q, None, np.random.default_rng(223), run)
        np.testing.assert_array_equal(p, P)
        np.testing.assert_array_equal(q, Q)
        np.testing.assert_allclose(se, 0.0, atol=1e-13)

        fixed = {**run, "fixed": True}
        with redirect_stdout(StringIO()):
            se = functions.bootRun(packGenotypes(G), p, q, None, np.random.default_rng(227), fixed)
        np.testing.assert_array_equal(p, P)
        np.testing.assert_array_equal(q, Q)
        np.testing.assert_allclose(se, 0.0, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
