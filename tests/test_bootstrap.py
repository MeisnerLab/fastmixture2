"""Regression tests for bootstrap."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from helpers import makeFixture, packGenotypes, writePlink

from fastmixture2 import fastmixture2 as application
from fastmixture2 import functions, utils
from fastmixture2.main import buildParser

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check bootstrap
class BootstrapTest(unittest.TestCase):
    def test_bootstrap_controls_and_map_block_selection(self):
        parser = buildParser()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = root / "panel"
            prefix.with_suffix(".bed").touch()
            prefix.with_suffix(".fam").touch()
            prefix.with_suffix(".bim").write_text(
                "".join(f"1 rs{j} {j} {j + 1} A C\n" for j in range(51))
                + "".join(f"2 rs{j} {j - 51} {j + 1} A C\n" for j in range(51, 101))
            )
            args = parser.parse_args(["--bfile", str(prefix), "-k", "3", "--bootstrap", "20"])
            application._validateArgs(args, False)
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
                application._validateArgs(args, False)
            except ValueError as err:
                self.assertIn("at least two replicates", str(err))
            else:
                raise AssertionError("Expected invalid bootstrap replicate count")

            args = parser.parse_args(["--beagle", str(root / "x.gz"), "-k", "3", "--bootstrap"])
            try:
                application._validateArgs(args, False)
            except ValueError as err:
                self.assertEqual(str(err), "Beagle bootstrap requires --bootstrap-block in SNPs")
            else:
                raise AssertionError("Expected missing Beagle bootstrap block")

    def test_bootstrap_cli_writes_annotated_standard_errors(self):
        geno = G[:80, :40]
        parser = buildParser()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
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
                application.main(args)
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
        for geno in (G, packGenotypes(G)):
            p, q = P.copy(), Q.copy()
            work = (
                np.zeros_like(q),
                np.empty_like(p),
                np.empty_like(p),
                np.empty_like(q),
                np.empty_like(q),
            )
            functions.bootQuasi(geno, p, q, *work, u, w, None, M)

            dup = G[s] if geno is G else packGenotypes(G[s])
            p_exp, q_exp = P[s].copy(), Q.copy()
            work = (
                np.zeros_like(q_exp),
                np.empty_like(p_exp),
                np.empty_like(p_exp),
                np.empty_like(q_exp),
                np.empty_like(q_exp),
            )
            functions.batQuasi(dup, p_exp, q_exp, *work, np.arange(M, dtype=np.uint32), None)
            np.testing.assert_allclose(p[s], p_exp, atol=2e-13, rtol=2e-13)
            np.testing.assert_allclose(q, q_exp, atol=2e-13, rtol=2e-13)

            q, q_exp = Q.copy(), Q.copy()
            work = np.zeros_like(q), np.empty_like(q), np.empty_like(q)
            functions.qBootQuasi(geno, P, q, *work, u, w, M)
            work = np.zeros_like(q_exp), np.empty_like(q_exp), np.empty_like(q_exp)
            functions.qBatQuasi(dup, P[s], q_exp, *work, np.arange(M, dtype=np.uint32))
            # QN amplifies the last-bit difference between weighted and repeated sums.
            np.testing.assert_allclose(q, q_exp, atol=1e-12, rtol=2e-13)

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
