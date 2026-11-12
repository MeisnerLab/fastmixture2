"""Regression tests for genotypes."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from pathlib import Path
from platform import machine
from unittest.mock import patch

import numpy as np
from helpers import _unpack, makeFixture, packGenotypes, referenceEmMap, writePlink

from fastmixture2 import defaults, em, kernels, shared, sqp, svd, utils
from fastmixture2.kernels import isMemoryMapped

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check genotypes
class GenotypesTest(unittest.TestCase):
    def test_packed_simd_is_selected_on_arm64(self):
        if machine().lower() in ("arm64", "aarch64"):
            self.assertTrue(svd.PACKED_SIMD)
            self.assertTrue(sqp.PACKED_SIMD)

    def test_packed_frequency_tables_cover_all_bytes_and_tails(self):
        codes = np.array([2, 9, 1, 0], dtype=np.uint8)
        raw = np.arange(256, dtype=np.uint8)
        for N in (*range(1, 9), 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1025):
            B = np.tile(raw[:, None], (1, (N + 3) // 4))
            G = np.empty((256, N), np.uint8)
            for i in range(N):
                G[:, i] = codes[(B[:, i >> 2] >> (2 * (i & 3))) & 3]
            obs = G != 9
            alleles = 2 * obs.sum(axis=1)
            counts = np.where(obs, G, 0).sum(axis=1)
            expected = np.divide(
                counts, alleles, out=np.full(256, -1.0), where=alleles != 0
            ).astype(np.float32)
            nrm = 2.0 * obs.sum(axis=0)
            f, q = np.empty(256, np.float32), np.empty(N)
            with self.subTest(samples=N):
                shared.inspectPackedRows(B, f, q, N, -1.0)
                np.testing.assert_array_equal(f, expected)
                np.testing.assert_array_equal(q, nrm)
                shared.estimateFreqPacked(B, f, N, empty=-1.0)
                np.testing.assert_array_equal(f, expected)
                shared.countPackedRows(B, q, N)
                np.testing.assert_array_equal(q, nrm)
                u = np.arange(255, -1, -1, dtype=np.uint32)
                w = np.arange(256, dtype=np.uint32)
                w[1] = np.iinfo(np.uint32).max
                w[::7] = 0
                want = np.sum(obs[u].sum(axis=1, dtype=np.uint64) * w.astype(np.uint64))
                self.assertEqual(shared.informativeWeightedCount(B, None, u, w, N), int(want))

    def test_weighted_counts_cover_unaligned_rows_and_vector_tails(self):
        for N in (31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1025):
            n = (N + 3) // 4
            raw = np.full(257 * n + 2, 0x55, np.uint8)
            B = raw[1:-1].reshape(257, n)
            for j in range(n):
                B[:, j] = (np.arange(257, dtype=np.uint16) * 173 + j * 31) % 256
            B.flags.writeable = False
            G = kernels.packedGenotypes(B, N)
            x = _unpack(G)
            keep = x != 9
            obs = keep.sum(axis=1, dtype=np.uint64)
            u = np.arange(256, -1, -1, dtype=np.uint32)
            w = np.arange(257, dtype=np.uint32)
            w[::7] = 0
            w[1::17] = np.iinfo(np.uint32).max
            with self.subTest(samples=N):
                counts = np.where(keep, x, 0).sum(axis=1)
                ref = np.divide(counts, 2 * obs, out=np.full(257, -1.0), where=obs != 0)
                f, q = np.empty(257, np.float32), np.empty(N)
                shared.inspectPackedRows(B, f, q, N, -1.0)
                np.testing.assert_array_equal(f, ref.astype(np.float32))
                np.testing.assert_array_equal(q, 2 * keep.sum(axis=0))
                shared.estimateFreqPacked(B, f, N, empty=-1.0)
                np.testing.assert_array_equal(f, ref.astype(np.float32))
                want = int(np.sum(obs[u] * w.astype(np.uint64)))
                self.assertEqual(kernels.stoppingCountWeighted(G, u, w), want)
                np.testing.assert_array_equal(raw[[0, -1]], 0x55)

    def test_packed_svd_decoder_covers_all_bytes_and_sample_tails(self):
        f = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        markers = np.arange(255, -1, -1, dtype=np.uint32)
        for n in (1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16):
            B = np.tile(np.arange(256, dtype=np.uint8)[:, None], (1, (n + 3) // 4))
            B.flags.writeable = False
            G = kernels.packedGenotypes(B, n)
            for fold in (False, True):
                data = kernels.foldView(G, 1, 4, 73) if fold else G
                geno = _unpack(data)
                ref = geno.astype(np.float32) - 2.0 * f[:, None]
                ref[geno == 9] = 0.0
                out = np.full((258, n), np.float32(12_345))
                mask = kernels._mask(data)
                with self.subTest(N=n, fold=fold):
                    svd.plinkChunkPacked(B, out[1:-1], f, n, 0, *mask)
                    np.testing.assert_array_equal(out[1:-1], ref)
                    np.testing.assert_array_equal(out[[0, -1]], np.full((2, n), 12_345))
                    svd.plinkChunkPackedIndexed(B, out[1:-1], markers, f, n, 0, *mask)
                    np.testing.assert_array_equal(out[1:-1], ref[markers])
                    np.testing.assert_array_equal(out[[0, -1]], np.full((2, n), 12_345))

    def test_packed_svd_decoder_preserves_simd_tails_unaligned_rows_and_zero_signs(self):
        f = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        f[1] = -0.0
        s = np.arange(255, -1, -1, dtype=np.uint32)
        for n in (1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129):
            raw = np.empty(256 * ((n + 3) // 4) + 2, np.uint8)
            B = raw[1:-1].reshape(256, -1)
            for j in range(B.shape[1]):
                B[:, j] = np.arange(256, dtype=np.uint8) ^ np.uint8((173 * j) & 255)
            B.flags.writeable = False
            G = kernels.packedGenotypes(B, n)
            for fold in (False, True):
                data = kernels.foldView(G, 1, 4, 73) if fold else G
                geno = _unpack(data)
                ref = geno.astype(np.float32) - np.float32(2.0) * f[:, None]
                ref[geno == 9] = 0.0
                for indexed in (False, True):
                    with self.subTest(N=n, fold=fold, indexed=indexed):
                        x = np.full(258 * n + 2, np.float32(12345))
                        out = x[1:-1].reshape(258, n)
                        utils._centeredChunk(data, out[1:-1], f, 0, s if indexed else None)
                        want = ref[s] if indexed else ref
                        np.testing.assert_array_equal(
                            out[1:-1].view(np.uint32), want.view(np.uint32)
                        )
                        np.testing.assert_array_equal(out[[0, -1]], np.full((2, n), 12345))
                        np.testing.assert_array_equal(x[[0, -1]], [12345, 12345])

    def test_packed_float64_decoder_matches_float32_bits_and_tile_offsets(self):
        f = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        f[:10] = [
            0.0,
            -0.0,
            np.nextafter(np.float32(0), np.float32(1)),
            1e-5,
            np.nextafter(np.float32(1e-5), np.float32(1)),
            0.5,
            np.nextafter(np.float32(0.5), np.float32(0)),
            1.0 - 1e-5,
            np.nextafter(np.float32(1), np.float32(0)),
            1.0,
        ]
        f.setflags(write=False)
        for n in (1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129):
            raw = np.empty(256 * ((n + 3) // 4) + 2, np.uint8)
            B = raw[1:-1].reshape(256, -1)
            for j in range(B.shape[1]):
                B[:, j] = np.arange(256, dtype=np.uint8) ^ np.uint8((173 * j) & 255)
            B.setflags(write=False)
            geno = _unpack(kernels.packedGenotypes(B, n))
            for b in (0, 1, 7, 255):
                r = 256 - b
                x = np.full((r + 2) * n + 2, 12345.0)
                out = x[1:-1].reshape(r + 2, n)
                ref = np.empty((r, n), dtype=np.float32)
                with self.subTest(N=n, offset=b):
                    svd.plinkChunkPacked(B, ref, f, n, b)
                    svd.plinkChunkPacked64(B, out[1:-1], f, n, b)
                    np.testing.assert_array_equal(
                        out[1:-1].view(np.uint64), ref.astype(np.float64).view(np.uint64)
                    )
                    np.testing.assert_array_equal(out[1:-1].view(np.uint64)[geno[b:] == 9], 0)
                    np.testing.assert_array_equal(out[[0, -1]], np.full((2, n), 12345))
                    np.testing.assert_array_equal(x[[0, -1]], [12345, 12345])

    def test_specialized_and_generic_em_maps_match_reference(self):
        rng = np.random.default_rng(101)
        M, N = 9, 67
        G = rng.integers(0, 3, (M, N), dtype=np.uint8)
        G[::3, ::11] = 9
        G[0], G[:, 0] = 9, 9
        B = packGenotypes(G)
        for K in (*range(2, 17), 17):
            P = rng.uniform(0.1, 0.9, (M, K))
            Q = rng.dirichlet(np.ones(K), N)
            q0 = Q[0].copy()
            Q[:, -1] = 0.0
            Q /= Q.sum(axis=1, keepdims=True)
            Q[0] = q0
            P_ref, Q_ref = referenceEmMap(G, P, Q)
            for tiled in (False, True):
                with self.subTest(K=K, tiled=tiled):
                    P1 = np.empty_like(P)
                    Q1 = np.empty_like(Q)
                    T = np.zeros_like(Q)
                    if tiled:
                        em.tiledPacked(B["data"], P, P1, Q, T, N)
                    else:
                        kernels.accelP(B, P, P1, Q, T)
                    em.accelQ(Q, Q1, T)
                    np.testing.assert_allclose(P1, P_ref, atol=2e-13, rtol=2e-13)
                    np.testing.assert_allclose(Q1, Q_ref, atol=2e-13, rtol=2e-13)
                    np.testing.assert_array_equal(P1[0], P[0])
                    np.testing.assert_array_equal(P1[:, -1], P[:, -1])
                    np.testing.assert_array_equal(Q1[0], Q[0])
                    if tiled:
                        em.tiledPacked(B["data"], P, None, Q, T, N)
                    else:
                        kernels.stepQ(B, P, Q, T)
                    em.accelQ(Q, Q1, T)
                    np.testing.assert_allclose(Q1, Q_ref, atol=2e-13, rtol=2e-13)

    def test_specialized_and_generic_likelihood_match_reference(self):
        rng = np.random.default_rng(103)
        M, N = 7, 67
        G = rng.integers(0, 3, (M, N), dtype=np.uint8)
        G_m = G.copy()
        G_m[::2, ::9] = 9
        for K in (*range(2, 17), 17):
            P = rng.uniform(0.1, 0.9, (M, K))
            Q = rng.dirichlet(np.ones(K), N)
            H = P @ Q.T
            ref = np.sum(G * np.log(H) + (2.0 - G) * np.log1p(-H))
            obs = G_m != 9
            ref_m = np.sum(G_m[obs] * np.log(H[obs]) + (2.0 - G_m[obs]) * np.log1p(-H[obs]))
            np.testing.assert_almost_equal(kernels.loglike(packGenotypes(G), P, Q), ref, decimal=10)
            np.testing.assert_almost_equal(
                kernels.loglikeMissing(packGenotypes(G_m), P, Q), ref_m, decimal=10
            )

    def test_packed_likelihood_sample_blocking_matches_dense_reference(self):
        rng = np.random.default_rng(314)
        M, K = 7, 5
        P = rng.uniform(0.1, 0.9, (M, K))
        for N in (1, 3, 4, 5, 63, 64, 65, 65_535, 65_536, 65_537, 70_003):
            Q = rng.dirichlet(np.ones(K), N)
            G = rng.integers(0, 3, size=(M, N), dtype=np.uint8)
            H = P @ Q.T
            for missing in (False, True):
                with self.subTest(N=N, missing=missing):
                    if missing:
                        G[::3, ::997] = 9
                    B = packGenotypes(G)
                    obs = G != 9
                    ref = np.sum(G[obs] * np.log(H[obs]) + (2.0 - G[obs]) * np.log1p(-H[obs]))
                    like = kernels.loglikeMissing if missing else kernels.loglike
                    np.testing.assert_allclose(like(B, P, Q), ref, atol=1e-8, rtol=0.0)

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

        obs = geno != 9
        f_ref = (np.where(obs, geno, 0).sum(axis=1) / (2 * obs.sum(axis=1))).astype(np.float32)
        f_pack = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(packed, f_pack)
        np.testing.assert_array_equal(f_pack, f_ref)

        h = P @ Q[:37].T
        d = geno[obs]
        ref = np.sum(d * np.log(h[obs]) + (2 - d) * np.log1p(-h[obs]))
        np.testing.assert_almost_equal(kernels.loglikeMissing(packed, P, Q[:37]), ref, decimal=8)

    def test_frequency_estimation_handles_empty_markers(self):
        geno = np.full((3, 7), 9, dtype=np.uint8)
        packed = packGenotypes(geno)
        fold = kernels.foldView(packed, 0, 2, 73)
        for data in (packed, fold):
            freq = np.empty(3, dtype=np.float32)
            kernels.estimateFreq(data, freq)
            np.testing.assert_array_equal(freq, np.full(3, 0.5, dtype=np.float32))

    def test_plink_reader_preserves_physical_marker_order(self):
        geno = G[:17, :13].copy()
        geno[::5, ::4] = 9
        geno[0] = 9
        with tempfile.TemporaryDirectory() as dr:
            prefix = Path(dr) / "tiny"
            writePlink(prefix, geno)
            packed, q_nrm, _, _ = utils.readPlink(str(prefix))
        np.testing.assert_array_equal(q_nrm, 2.0 * np.sum(geno != 9, axis=0))
        np.testing.assert_array_equal(_unpack(packed), geno)
        obs = geno != 9
        count = 2 * obs.sum(axis=1)
        f_ref = np.divide(
            np.where(obs, geno, 0).sum(axis=1),
            count,
            out=np.full(geno.shape[0], 0.5),
            where=count > 0,
        ).astype(np.float32)
        f_obs = np.empty_like(f_ref)
        kernels.estimateFreq(packed, f_obs)
        np.testing.assert_array_equal(f_obs, f_ref)
        with self.assertRaises(ValueError):
            utils.initializeUnsupervised(packed, K, np.random.default_rng(31))

    def test_plink_reader_memory_maps_large_packed_payload_without_shuffling(self):
        geno = G[:17, :13].copy()
        geno[::5, ::4] = 9
        with tempfile.TemporaryDirectory() as dr:
            prefix = Path(dr) / "mapped"
            writePlink(prefix, geno)
            with patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0):
                mapped, q_nrm, _, _ = utils.readPlink(str(prefix))
                self.assertTrue(isMemoryMapped(mapped))
                np.testing.assert_array_equal(_unpack(mapped), geno)
                np.testing.assert_array_equal(q_nrm, 2.0 * np.sum(geno != 9, axis=0))
                del mapped

    def test_plink_reader_rejects_dimension_mismatch(self):
        geno = G[:17, :13]
        with tempfile.TemporaryDirectory() as dr:
            prefix = Path(dr) / "mismatch"
            bim = "1 rs 0 1 A C\n" * (geno.shape[0] - 1)
            writePlink(prefix, geno, bim=bim)
            with self.assertRaises(ValueError):
                utils.readPlink(str(prefix))

    def test_packed_svd_tiles_match_centered_reference(self):
        geno = G[:, :37].copy()
        geno[::11, ::7] = 9
        packed = packGenotypes(geno)
        for data in (packed, kernels.foldView(packed, 1, 4, 73)):
            ref = _unpack(data)
            obs = ref != 9
            count = 2 * obs.sum(axis=1)
            f = np.divide(
                np.where(obs, ref, 0).sum(axis=1), count, out=np.full(M, 0.5), where=count > 0
            ).astype(np.float32)
            x = ref.astype(np.float32) - 2.0 * f[:, None]
            x[~obs] = 0.0
            out = np.empty((31, 37), dtype=np.float32)
            mask = kernels._mask(data)
            svd.plinkChunkPacked(data["data"], out, f, 37, 7, *mask)
            np.testing.assert_array_equal(out, x[7:38])
            markers = np.arange(M - 1, -1, -2, dtype=np.uint32)
            svd.plinkChunkPackedIndexed(data["data"], out, markers, f, 37, 3, *mask)
            np.testing.assert_array_equal(out, x[markers[3:34]])

    def test_p_writer_preserves_physical_marker_order(self):
        with tempfile.TemporaryDirectory() as dr:
            output = Path(dr) / "frequencies.P"
            utils.saveP(output, P, chunk=17)
            actual = np.loadtxt(output)
        np.testing.assert_allclose(actual, P, atol=5e-11, rtol=0.0)

    def test_matrix_blocks_match_savetxt_bytes_at_rounding_and_storage_edges(self):
        edge = np.array(
            [
                0.0,
                -0.0,
                1e-5,
                1.0 - 1e-5,
                0.12345678905,
                np.nextafter(0.12345678905, 0.0),
                np.nextafter(0.12345678905, 1.0),
                np.finfo(float).tiny,
                np.nextafter(0.0, 1.0),
                np.finfo(float).max,
                np.nan,
                np.inf,
                -np.inf,
            ]
        )
        x = np.resize(edge, (2741, 3))
        cases = (
            x,
            x.T,
            x[::2, ::2],
            x.astype(np.longdouble),
            x[:0],
            x[:3, :0],
            x[:3, 0],
            np.array([[0.0, -0.0, 0.1], [1e-5, 0.5, 1.0]], np.float32),
            np.arange(12, dtype=np.int64).reshape(4, 3),
            np.ma.array([[0.1, 0.2], [0.3, 0.4]], mask=[[True, False], [False, True]]),
            np.array([[0.1 + 0.2j, -0.0 - 0.5j]]),
        )
        with tempfile.TemporaryDirectory() as dr:
            for i, a in enumerate(cases):
                expected = Path(dr) / "reference.txt"
                np.savetxt(expected, a, fmt=defaults.OUTPUT_FORMAT)
                for save in (utils.saveP, utils.saveQ):
                    for chunk in (7, 65_536):
                        with self.subTest(case=i, writer=save.__name__, chunk=chunk):
                            path = Path(dr) / "matrix.txt"
                            save(path, a, chunk=chunk)
                            self.assertEqual(path.read_bytes(), expected.read_bytes())

    def test_annotated_blocks_preserve_exact_text_and_streamed_metadata(self):
        rng = np.random.default_rng(229)
        x = rng.uniform(1e-5, 1.0 - 1e-5, (2741, 3))
        x[:2] = [0.0, -0.0, 0.12345678905]
        with tempfile.TemporaryDirectory() as dr:
            for save, head in ((utils.saveP, ("SNP", "A1", "A2")), (utils.saveQ, ("FID", "IID"))):
                rows = [tuple(f"{key}α{i}" for key in head) for i in range(len(x))]
                fmt = "\t".join([defaults.OUTPUT_FORMAT] * x.shape[1]) + "\n"
                ref = "\t".join((*head, "POP1", "POP2", "POP3")) + "\n"
                ref += "".join("\t".join(row) + "\t" + fmt % tuple(a) for row, a in zip(rows, x))
                expected = Path(dr) / "reference.txt"
                expected.write_text(ref)
                for chunk in (7, 65_536):
                    with self.subTest(writer=save.__name__, chunk=chunk):
                        path = Path(dr) / "matrix.txt"
                        save(path, x, rows=iter(rows), chunk=chunk)
                        self.assertEqual(path.read_bytes(), expected.read_bytes())

    def test_matrix_writers_use_fixed_precision_and_dimensions(self):
        q = np.array([[0.123456789123, 0.4, 0.476543210877], [1e-5, 0.5, 0.49999]])
        p = np.array([[1e-5, 0.123456789123, 0.5], [1.0 - 1e-5, 0.7, 0.3]])
        se = np.array([[0.0, 1e-12, 0.123456789123], [1e-7, 0.1, 0.2]])
        with tempfile.TemporaryDirectory() as dr:
            for ext, x, save, head in (
                ("Q", q, utils.saveQ, ("FID", "IID")),
                ("P", p, utils.saveP, ("SNP", "A1", "A2")),
                ("Q_se", se, utils.saveQ, ("FID", "IID")),
            ):
                for info in (False, True):
                    with self.subTest(matrix=ext, annotated=info):
                        rows = [tuple(f"{key}{i}" for key in head) for i in range(len(x))]
                        pth = Path(dr) / f"matrix.{ext}"
                        save(pth, x, rows=iter(rows) if info else None, chunk=1)
                        lines = pth.read_text().splitlines()
                        n = len(head) if info else 0
                        self.assertEqual(len(lines), len(x) + info)
                        if info:
                            self.assertEqual(lines[0].split(), [*head, "POP1", "POP2", "POP3"])
                            self.assertEqual(
                                [line.split()[:n] for line in lines[1:]], list(map(list, rows))
                            )
                        self.assertTrue(all(len(line.split()) == n + 3 for line in lines[info:]))
                        actual = np.loadtxt(
                            pth, skiprows=int(info), usecols=range(n, n + 3), ndmin=2
                        )
                        np.testing.assert_allclose(actual, x, atol=5e-11, rtol=0.0)
                        if ext == "P":
                            self.assertEqual(lines[int(info)].split()[n], "0.0000100000")
                            self.assertEqual(lines[int(info) + 1].split()[n], "0.9999900000")

    def test_matrix_writers_replace_outputs_atomically(self):
        with tempfile.TemporaryDirectory() as dr:
            pth = Path(dr) / "ancestry.P"
            pth.write_text("accepted\n")
            rows = iter((("rs1", "A", "C"),))
            with self.assertRaisesRegex(ValueError, "metadata do not match"):
                utils.saveP(pth, P[:2], rows=rows)
            self.assertEqual(pth.read_text(), "accepted\n")
            self.assertEqual(list(Path(dr).glob(".ancestry.P.*.tmp")), [])
            with self.assertRaises(TypeError):
                utils.saveP(pth, np.array([[0.1, "invalid"]], dtype=object))
            self.assertEqual(pth.read_text(), "accepted\n")
            self.assertEqual(list(Path(dr).glob(".ancestry.P.*.tmp")), [])

    def test_annotated_matrix_io_validates_and_aligns_metadata(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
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
