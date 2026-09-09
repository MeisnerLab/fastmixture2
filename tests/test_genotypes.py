"""Regression tests for genotypes."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import _unpack, makeFixture, packGenotypes, referenceEmMap, writePlink

from fastmixture2 import defaults, em, kernels, shared, utils
from fastmixture2.kernels import isMemoryMapped

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check genotypes
class GenotypesTest(unittest.TestCase):
    def test_specialized_and_generic_em_maps_match_reference(self):
        from fastmixture2 import kernels

        rng = np.random.default_rng(101)
        markers, samples = 9, 67
        geno = rng.integers(0, 3, (markers, samples), dtype=np.uint8)
        geno[::3, ::11] = 9
        packed = packGenotypes(geno)
        for components in (*range(2, 17), 17):
            p = rng.uniform(0.1, 0.9, (markers, components))
            q = rng.dirichlet(np.ones(components), samples)
            expected_p, expected_q = referenceEmMap(geno, p, q)
            for kernel, data in ((em.accelP, geno), (kernels.accelP, packed)):
                p_next = np.empty_like(p)
                q_next = np.empty_like(q)
                workspace = np.zeros_like(q)
                kernel(data, p.copy(), p_next, q, workspace)
                em.accelQ(q, q_next, workspace, markers)
                np.testing.assert_allclose(p_next, expected_p, atol=2e-13, rtol=2e-13)
                np.testing.assert_allclose(q_next, expected_q, atol=2e-13, rtol=2e-13)
            for kernel, data in ((em.stepQ, geno), (kernels.stepQ, packed)):
                q_next = np.empty_like(q)
                workspace = np.zeros_like(q)
                kernel(data, p, q, workspace)
                em.accelQ(q, q_next, workspace, markers)
                np.testing.assert_allclose(q_next, expected_q, atol=2e-13, rtol=2e-13)

    def test_specialized_and_generic_likelihood_match_reference(self):
        rng = np.random.default_rng(103)
        markers, samples = 7, 67
        geno = rng.integers(0, 3, (markers, samples), dtype=np.uint8)
        missing = geno.copy()
        missing[::2, ::9] = 9
        for components in (*range(2, 17), 17):
            p = rng.uniform(0.1, 0.9, (markers, components))
            q = rng.dirichlet(np.ones(components), samples)
            h = p @ q.T
            expected = np.sum(geno * np.log(h) + (2.0 - geno) * np.log1p(-h))
            observed = missing != 9
            expected_missing = np.sum(
                missing[observed] * np.log(h[observed])
                + (2.0 - missing[observed]) * np.log1p(-h[observed])
            )
            np.testing.assert_almost_equal(shared.loglike(geno, p, q), expected, decimal=10)
            np.testing.assert_almost_equal(
                kernels.loglike(packGenotypes(geno), p, q), expected, decimal=10
            )
            np.testing.assert_almost_equal(
                shared.loglike(missing, p, q, True), expected_missing, decimal=10
            )
            np.testing.assert_almost_equal(
                kernels.loglikeMissing(packGenotypes(missing), p, q), expected_missing, decimal=10
            )

    def test_packed_likelihood_sample_blocking_matches_decoded_reference(self):
        rng = np.random.default_rng(314)
        marker_count, sample_count, components = 7, 70_003, 5
        p = rng.uniform(0.1, 0.9, (marker_count, components))
        q = rng.dirichlet(np.ones(components), sample_count)
        geno = rng.integers(0, 3, size=(marker_count, sample_count), dtype=np.uint8)
        geno[::3, ::997] = 9
        packed = packGenotypes(geno)
        h = p @ q.T
        observed = geno != 9
        expected = np.sum(
            geno[observed] * np.log(h[observed]) + (2.0 - geno[observed]) * np.log1p(-h[observed])
        )
        np.testing.assert_allclose(shared.loglike(geno, p, q, True), expected, atol=1e-8, rtol=0.0)
        np.testing.assert_allclose(
            kernels.loglikeMissing(packed, p, q), expected, atol=1e-8, rtol=0.0
        )

    def test_packed_em_reduction_is_reproducible(self):
        packed = packGenotypes(G)
        p_res = []
        q_res = []
        for _ in range(3):
            P1 = np.empty_like(P)
            T = np.zeros_like(Q)
            kernels.accelP(packed, P, P1, Q, T)
            p_res.append(P1)
            q_res.append(T)
        for res in p_res[1:]:
            np.testing.assert_array_equal(res, p_res[0])
        for res in q_res[1:]:
            np.testing.assert_array_equal(res, q_res[0])

    def test_packed_roundtrip_frequency_and_likelihood(self):
        geno = G[:, :37].copy()
        geno[::11, ::7] = 9
        packed = packGenotypes(geno)
        self.assertNotIn("decoded", packed)
        np.testing.assert_array_equal(_unpack(packed), geno)
        self.assertEqual(packed["data"].nbytes, M * ((37 + 3) // 4))

        decoded_frequency = np.zeros(M, dtype=np.float32)
        packed_frequency = np.zeros_like(decoded_frequency)
        shared.estimateFreq(geno, decoded_frequency)
        kernels.estimateFreq(packed, packed_frequency)
        np.testing.assert_allclose(packed_frequency, decoded_frequency, atol=0.0)

        p = P.copy()
        q = Q[:37].copy()
        decoded_like = shared.loglike(geno, p, q, True)
        packed_like = kernels.loglikeMissing(packed, p, q)
        np.testing.assert_almost_equal(packed_like, decoded_like, decimal=8)

    def test_frequency_estimation_handles_empty_markers(self):
        geno = np.full((3, 7), 9, dtype=np.uint8)
        packed = packGenotypes(geno)
        fold = kernels.foldView(packed, 0, 2, 73)
        for data in (geno, packed, fold):
            freq = np.empty(3, dtype=np.float32)
            kernels.estimateFreq(data, freq)
            np.testing.assert_array_equal(freq, np.full(3, 0.5, dtype=np.float32))

    def test_plink_reader_preserves_physical_marker_order(self):
        geno = G[:17, :13].copy()
        geno[::5, ::4] = 9
        geno[0] = 9
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "tiny"
            writePlink(prefix, geno)
            packed, packed_nrm, _, _ = utils.readPlink(str(prefix), packed=True)
            decoded, decoded_nrm, _, _ = utils.readPlink(str(prefix), packed=False)
        np.testing.assert_array_equal(packed_nrm, decoded_nrm)
        np.testing.assert_array_equal(_unpack(packed), decoded)
        np.testing.assert_array_equal(decoded, geno)
        expected_freq = np.empty(geno.shape[0], dtype=np.float32)
        shared.estimateFreq(decoded, expected_freq)
        actual_freq = np.empty_like(expected_freq)
        kernels.estimateFreq(packed, actual_freq)
        np.testing.assert_array_equal(actual_freq, expected_freq)
        with self.assertRaises(ValueError):
            utils.initializeUnsupervised(packed, K, np.random.default_rng(31))

    def test_plink_reader_memory_maps_large_packed_payload_without_shuffling(self):
        geno = G[:17, :13].copy()
        geno[::5, ::4] = 9
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "mapped"
            writePlink(prefix, geno)
            with patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0):
                mapped, q_nrm, _, _ = utils.readPlink(str(prefix), packed=True)
                self.assertTrue(isMemoryMapped(mapped))
                np.testing.assert_array_equal(_unpack(mapped), geno)
                np.testing.assert_array_equal(q_nrm, 2.0 * np.sum(geno != 9, axis=0))
                del mapped

    def test_plink_reader_rejects_dimension_mismatch(self):
        geno = G[:17, :13]
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "mismatch"
            bim = "1 rs 0 1 A C\n" * (geno.shape[0] - 1)
            writePlink(prefix, geno, bim=bim)
            with self.assertRaises(ValueError):
                utils.readPlink(str(prefix))

    def test_packed_em_and_svd_match_decoded_kernels(self):
        packed = packGenotypes(G)
        p_decoded, q_decoded = P.copy(), Q.copy()
        p_packed, q_packed = P.copy(), Q.copy()
        workspace_decoded = np.zeros_like(q_decoded)
        workspace_packed = np.zeros_like(q_packed)
        p1_decoded, p1_packed = np.empty_like(P), np.empty_like(P)

        em.accelP(G, p_decoded, p1_decoded, q_decoded, workspace_decoded)
        from fastmixture2 import kernels

        kernels.accelP(packed, p_packed, p1_packed, q_packed, workspace_packed)
        np.testing.assert_allclose(p1_packed, p1_decoded, atol=1e-12)
        np.testing.assert_allclose(workspace_packed, workspace_decoded, atol=1e-10)

        frequencies = np.zeros(M, dtype=np.float32)
        shared.estimateFreq(G, frequencies)
        x_decoded = np.empty((31, N), dtype=np.float32)
        x_packed = np.empty_like(x_decoded)
        from fastmixture2 import svd

        svd.plinkChunk(G, x_decoded, frequencies, 7)
        svd.plinkChunkPacked(packed["data"], x_packed, frequencies, packed["samples"], 7)
        np.testing.assert_array_equal(x_packed, x_decoded)

    def test_p_writer_preserves_physical_marker_order(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "frequencies.P"
            utils.saveP(output, P, chunk=17)
            actual = np.loadtxt(output)
        np.testing.assert_allclose(actual, P, atol=5e-11, rtol=0.0)

    def test_matrix_writers_replace_outputs_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            pth = Path(directory) / "ancestry.P"
            pth.write_text("accepted\n")
            rows = iter((("rs1", "A", "C"),))
            with self.assertRaisesRegex(ValueError, "metadata do not match"):
                utils.saveP(pth, P[:2], rows=rows)
            self.assertEqual(pth.read_text(), "accepted\n")
            self.assertEqual(list(Path(directory).glob(".ancestry.P.*.tmp")), [])

    def test_annotated_matrix_io_validates_and_aligns_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = root / "panel"
            prefix.with_suffix(".fam").write_text("F1 I1 0 0 0 -9\nF2 I2 0 0 0 -9\n")
            prefix.with_suffix(".bim").write_text(
                "1 rs1 0 1 A C\n1 rs2 0 2 A C\n1 rs3 0 3 A C\n1 rs4 0 4 A C\n"
            )
            q = np.array([[0.2, 0.8], [0.7, 0.3]])
            p = np.array([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]])
            qth, pth = root / "panel.Q", root / "panel.P"
            utils.saveQ(qth, q, rows=utils.sampleRows(bfile=prefix), chunk=1)
            utils.saveP(pth, p, rows=utils.variantRows(bfile=prefix), chunk=2)
            self.assertEqual(qth.read_text().splitlines()[0], "FID\tIID\tPOP1\tPOP2")
            self.assertEqual(pth.read_text().splitlines()[0], "SNP\tA1\tA2\tPOP1\tPOP2")

            yth = root / "labels.txt"
            yth.write_text("FID IID POP\nF1 I1 1\nF2 I2 0\n")
            y, info = utils.readSupervision(yth, 2, utils.sampleRows(bfile=prefix))
            np.testing.assert_array_equal(y, [1, 0])
            self.assertTrue(info)
            yth.write_text("FID IID POP\nF1 I1 1\nF2 IX 0\n")
            with self.assertRaisesRegex(ValueError, "FID/IID"):
                utils.readSupervision(yth, 2, utils.sampleRows(bfile=prefix))

            aligned = root / "aligned.P"
            aligned.write_text(
                "SNP A1 A2 POP1 POP2\n"
                "rs1 A C 0.1 0.9\n"
                "rs2 C A 0.2 0.8\n"
                "rs3 T G 0.3 0.7\n"
                "rs4 G T 0.4 0.6\n"
            )
            actual, flips, ambiguous, pops = utils.readProjection(
                aligned, 4, 2, utils.variantRows(bfile=prefix)
            )
            expected = p.copy()
            expected[[1, 3]] = 1.0 - expected[[1, 3]]
            np.testing.assert_allclose(actual, expected)
            self.assertEqual(flips, 2)
            self.assertEqual(ambiguous, 0)
            self.assertEqual(pops, ("POP1", "POP2"))

            bad = root / "bad.P"
            bad.write_text(aligned.read_text().replace("rs3 T G", "rsX T G"))
            with self.assertRaisesRegex(ValueError, "SNP identifiers"):
                utils.readProjection(bad, 4, 2, utils.variantRows(bfile=prefix))
            bad.write_text(aligned.read_text().replace("0.3 0.7", "1.3 0.7"))
            with self.assertRaisesRegex(ValueError, "between zero and one"):
                utils.readProjection(bad, 4, 2, utils.variantRows(bfile=prefix))

            plain = root / "plain.P"
            np.savetxt(plain, p)
            actual, flips, ambiguous, pops = utils.readProjection(
                plain, 4, 2, utils.variantRows(bfile=prefix)
            )
            np.testing.assert_allclose(actual, p)
            self.assertIs(flips, None)
            self.assertIs(ambiguous, None)
            self.assertIs(pops, None)
            bad_plain = p.copy()
            bad_plain[0, 0] = -0.1
            np.savetxt(plain, bad_plain)
            with self.assertRaisesRegex(ValueError, "between zero and one"):
                utils.readProjection(plain, 4, 2, utils.variantRows(bfile=prefix))
            np.savetxt(plain, p)
            with self.assertRaisesRegex(ValueError, "requires an annotated projection"):
                utils.readProjection(plain, 4, 2, utils.variantRows(bfile=prefix), True)

            strand = root / "strand.P"
            strand.write_text("SNP A1 A2 POP1 POP2\nrsA A T 0.1 0.9\nrsC G C 0.2 0.8\n")
            rows = (("rsA", "A", "T"), ("rsC", "C", "G"))
            with self.assertRaisesRegex(ValueError, "Strand-ambiguous projection variant rsA"):
                utils.readProjection(strand, 2, 2, iter(rows))
            actual, flips, ambiguous, pops = utils.readProjection(
                strand, 2, 2, iter(rows), allow_ambiguous=True
            )
            np.testing.assert_allclose(actual, [[0.1, 0.9], [0.8, 0.2]])
            self.assertEqual(flips, 1)
            self.assertEqual(ambiguous, 2)
            self.assertEqual(pops, ("POP1", "POP2"))


if __name__ == "__main__":
    unittest.main()
