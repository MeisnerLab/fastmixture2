"""Regression tests for genotypes, PLINK I/O, and matrix formatting."""

__author__ = "Jonas Meisner"

import tempfile
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from platform import machine
from unittest.mock import patch

import numpy as np
from helpers import _unpack, makeFixture, packGenotypes, referenceEmMap, writePlink

from fastmixture2 import defaults, em, kernels, shared, sqp, svd, utils
from fastmixture2.kernels import isMemoryMapped

M, N, K, G, P, Q = makeFixture()


### Check genotypes, packed kernels, PLINK I/O, and annotated writers
class GenotypesTest(unittest.TestCase):
    def test_projection_fixed_text_matches_numpy_rounding(self):
        rng = np.random.default_rng(712)
        x = rng.integers(0, 10**10, size=(1_027, 9))
        text = "1.0000000000 " + "0.0000000000 " * 7 + "0.0000000001\n"
        text += "\n".join(" ".join(f"0.{n:010d}" for n in row) for row in x)
        ref = np.loadtxt(StringIO(text))
        P = np.empty_like(ref)
        self.assertEqual(shared.projectionBlock(text, P, False), len(P))
        np.testing.assert_array_equal(P.view(np.uint64), ref.view(np.uint64))

    def test_projection_reads_mixed_text_once_across_block_boundaries(self):
        with tempfile.TemporaryDirectory() as dr:
            pth = Path(dr) / "panel.P"
            data = (
                "rs1\tA\tC\t0.0000000001\t1.0000000000\r\n"
                "\r\n"
                "rs2 c a .25 1e-8\r\n"
                "rsé a c -0 0.33333333333333331"
            )
            pth.write_bytes(("\r\nSNP A1 A2 p1 p2\r\n" + data).encode())
            ref = np.loadtxt(pth, usecols=(3, 4), skiprows=2)
            ref[1] = 1.0 - ref[1]
            rows = [("rs1", "A", "C"), ("rs2", "A", "C"), ("rsé", "A", "C")]
            with (
                patch.object(defaults, "PROJECTION_BLOCK_BYTES", 32),
                patch("builtins.open", wraps=open) as opened,
            ):
                P, flips, ambig, pops = utils.readProjection(pth, 3, 2, rows)
                self.assertEqual(sum(c.args[0] == pth for c in opened.call_args_list), 1)
                with self.assertRaisesRegex(ValueError, "Projection P matrix must have shape"):
                    utils.readProjection(pth, 2, 2, rows)
            np.testing.assert_array_equal(P.view(np.uint64), ref.view(np.uint64))
            self.assertEqual((flips, ambig, pops), (1, 0, ("p1", "p2")))

    def test_projection_variable_decimal_fast_path_and_fallbacks(self):
        rng = np.random.default_rng(719)
        rows = ["0 1 0.5 1.0 # inline note", "1 0 1.000000 0.000000#tight"]
        for nd in range(1, 16):
            hi = 10**nd
            vals = rng.integers(0, hi, size=4)
            rows.append(" ".join(f"0.{v:0{nd}d}" for v in vals))
        rows.append("0.333333333333333 0.999999999999999 0.000000000000001 1.000000000000000")
        text = "\n".join(rows) + "\n"
        ref = np.loadtxt(StringIO(text))
        P = np.empty_like(ref)
        self.assertEqual(shared.projectionBlock(text, P, False), len(P))
        np.testing.assert_array_equal(P.view(np.uint64), ref.view(np.uint64))

        # Short rows ("0 1\n") and annotated ADMIXTURE %.6f rows must stay on the fast path
        short_text = "0 1\n" * 64
        P_short = np.empty((64, 2))
        self.assertEqual(shared.projectionBlock(short_text, P_short, False), 64)
        np.testing.assert_array_equal(P_short, np.tile([0.0, 1.0], (64, 1)))

        ann_rows = [f"rs{i}\tA\tC\t{i / 63:.6f}\t{1.0 - i / 63:.6f}" for i in range(64)]
        ann_text = "\n".join(ann_rows) + "\n"
        P_ann = np.empty((64, 2))
        self.assertEqual(shared.projectionBlock(ann_text, P_ann, True), 64)
        ref_ann = np.loadtxt(StringIO(ann_text), usecols=(3, 4))
        np.testing.assert_array_equal(P_ann.view(np.uint64), ref_ann.view(np.uint64))

        with tempfile.TemporaryDirectory() as dr:
            admix = Path(dr) / "admix.P"
            admix.write_text("\n".join(f"{v:.6f} {1.0 - v:.6f}" for v in np.linspace(0, 1, 17)))
            with patch.object(np, "loadtxt", side_effect=AssertionError("unexpected fallback")):
                got, flips, ambig, pops = utils.readProjection(admix, 17, 2)
            self.assertEqual((flips, ambig, pops), (None, None, None))
            np.testing.assert_array_equal(got.view(np.uint64), np.loadtxt(admix).view(np.uint64))

        # Edge formats that must safely fall back to np.loadtxt
        buf = np.empty((2, 2))
        for bad, info in (
            ("0.3333333333333333 0.5\n", False),
            ("0. 1.\n", False),
            (".5 0.5\n", False),
            ("1e-5 0.5\n", False),
            ("0.5e-1 0.5\n", False),
            ("+0.5 0.5\n", False),
            ("-0.0 0.5\n", False),
            ("00 1\n", False),
            ("1.000001 0.0\n", False),
            ("0.5 0.5 0.5\n", False),
            ("rs1 A C 0.5 0.5#c\n", True),
        ):
            with self.subTest(bad=bad, info=info):
                self.assertEqual(shared.projectionBlock(bad, buf, info), -1)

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

    def test_packed_svd_decoder_preserves_simd_tails_unaligned_rows_and_zero_signs(self):
        f = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        f[1] = -0.0
        s = np.arange(255, -1, -1, dtype=np.uint32)
        for n in (*range(1, 10), *range(13, 18), 31, 32, 33, 63, 64, 65, 127, 128, 129):
            raw = np.empty(256 * ((n + 3) // 4) + 2, np.uint8)
            B = raw[1:-1].reshape(256, -1)
            for j in range(B.shape[1]):
                B[:, j] = np.arange(256, dtype=np.uint8) ^ np.uint8((173 * j) & 255)
            B.flags.writeable = False
            G_n = kernels.packedGenotypes(B, n)
            for fold in (False, True):
                data = kernels.foldView(G_n, 1, 4, 73) if fold else G_n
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
        geno = G[:, :37].copy()
        geno[::11, ::7] = 9
        packed = packGenotypes(geno)
        for data in (packed, kernels.foldView(packed, 1, 4, 73)):
            ref = _unpack(data)
            obs = ref != 9
            count = 2 * obs.sum(axis=1)
            f_tile = np.divide(
                np.where(obs, ref, 0).sum(axis=1), count, out=np.full(M, 0.5), where=count > 0
            ).astype(np.float32)
            x = ref.astype(np.float32) - 2.0 * f_tile[:, None]
            x[~obs] = 0.0
            out = np.empty((31, 37), dtype=np.float32)
            mask = kernels._mask(data)
            svd.plinkChunkPacked(data["data"], out, f_tile, 37, 7, *mask)
            np.testing.assert_array_equal(out, x[7:38])
            markers = np.arange(M - 1, -1, -2, dtype=np.uint32)
            svd.plinkChunkPackedIndexed(data["data"], out, markers, f_tile, 37, 3, *mask)
            np.testing.assert_array_equal(out, x[markers[3:34]])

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
        m, n = 9, 67
        g = rng.integers(0, 3, (m, n), dtype=np.uint8)
        g[::3, ::11] = 9
        g[0], g[:, 0] = 9, 9
        B = packGenotypes(g)
        for k in (*range(2, 17), 17):
            p = rng.uniform(0.1, 0.9, (m, k))
            q = rng.dirichlet(np.ones(k), n)
            q0 = q[0].copy()
            q[:, -1] = 0.0
            q /= q.sum(axis=1, keepdims=True)
            q[0] = q0
            p_ref, q_ref = referenceEmMap(g, p, q)
            for tiled in (False, True):
                with self.subTest(K=k, tiled=tiled):
                    p1 = np.empty_like(p)
                    q1 = np.empty_like(q)
                    t = np.zeros_like(q)
                    if tiled:
                        em.tiledPacked(B["data"], p, p1, q, t, n)
                    else:
                        kernels.accelP(B, p, p1, q, t)
                    em.accelQ(q, q1, t)
                    np.testing.assert_allclose(p1, p_ref, atol=1e-12, rtol=1e-12)
                    np.testing.assert_allclose(q1, q_ref, atol=1e-12, rtol=1e-12)
                    np.testing.assert_array_equal(p1[0], p[0])
                    np.testing.assert_array_equal(p1[:, -1], p[:, -1])
                    np.testing.assert_array_equal(q1[0], q[0])
                    if tiled:
                        em.tiledPacked(B["data"], p, None, q, t, n)
                    else:
                        kernels.stepQ(B, p, q, t)
                    em.accelQ(q, q1, t)
                    np.testing.assert_allclose(q1, q_ref, atol=1e-12, rtol=1e-12)

    def test_specialized_and_generic_likelihood_match_reference(self):
        rng = np.random.default_rng(103)
        m, n = 7, 67
        g = rng.integers(0, 3, (m, n), dtype=np.uint8)
        g_m = g.copy()
        g_m[::2, ::9] = 9
        for k in (*range(2, 17), 17):
            p = rng.uniform(0.1, 0.9, (m, k))
            q = rng.dirichlet(np.ones(k), n)
            H = p @ q.T
            ref = np.sum(g * np.log(H) + (2.0 - g) * np.log1p(-H))
            obs = g_m != 9
            ref_m = np.sum(g_m[obs] * np.log(H[obs]) + (2.0 - g_m[obs]) * np.log1p(-H[obs]))
            np.testing.assert_almost_equal(kernels.loglike(packGenotypes(g), p, q), ref, decimal=10)
            np.testing.assert_almost_equal(
                kernels.loglikeMissing(packGenotypes(g_m), p, q), ref_m, decimal=10
            )

    def test_packed_likelihood_sample_blocking_matches_dense_reference(self):
        rng = np.random.default_rng(314)
        m, k = 7, 5
        p = rng.uniform(0.1, 0.9, (m, k))
        for n in (1, 3, 4, 5, 63, 64, 65, 65_535, 65_536, 65_537, 70_003):
            q = rng.dirichlet(np.ones(k), n)
            g = rng.integers(0, 3, size=(m, n), dtype=np.uint8)
            H = p @ q.T
            for missing in (False, True):
                with self.subTest(N=n, missing=missing):
                    if missing:
                        g[::3, ::997] = 9
                    B = packGenotypes(g)
                    obs = g != 9
                    ref = np.sum(g[obs] * np.log(H[obs]) + (2.0 - g[obs]) * np.log1p(-H[obs]))
                    like = kernels.loglikeMissing if missing else kernels.loglike
                    np.testing.assert_allclose(like(B, p, q), ref, atol=1e-8, rtol=0.0)

    def test_packed_em_reduction_is_reproducible(self):
        packed = packGenotypes(G)
        p_res, q_res = [], []
        for _ in range(3):
            p1 = np.empty_like(P)
            t = np.zeros_like(Q)
            kernels.accelP(packed, P, p1, Q, t)
            p_res.append(p1)
            q_res.append(t)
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

        empty = packGenotypes(np.full((3, 7), 9, dtype=np.uint8))
        for data in (empty, kernels.foldView(empty, 0, 2, 73)):
            freq = np.empty(3, dtype=np.float32)
            kernels.estimateFreq(data, freq)
            np.testing.assert_array_equal(freq, np.full(3, 0.5, dtype=np.float32))

    def test_plink_reader_handles_order_memmap_and_dimension_mismatch(self):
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

            with patch.object(defaults, "MEMMAP_THRESHOLD_BYTES", 0):
                mapped, m_nrm, _, _ = utils.readPlink(str(prefix))
                self.assertTrue(isMemoryMapped(mapped))
                np.testing.assert_array_equal(_unpack(mapped), geno)
                np.testing.assert_array_equal(m_nrm, q_nrm)
                del mapped

            mismatch = Path(dr) / "mismatch"
            bim = "1 rs 0 1 A C\n" * (geno.shape[0] - 1)
            writePlink(mismatch, geno, bim=bim)
            with self.assertRaises(ValueError):
                utils.readPlink(str(mismatch))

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

    def test_matrix_writers_preserve_order_precision_and_metadata(self):
        rng = np.random.default_rng(229)
        x = rng.uniform(1e-5, 1.0 - 1e-5, (2741, 3))
        x[:2] = [0.0, -0.0, 0.12345678905]
        q = np.array([[0.123456789123, 0.4, 0.476543210877], [1e-5, 0.5, 0.49999]])
        p = np.array([[1e-5, 0.123456789123, 0.5], [1.0 - 1e-5, 0.7, 0.3]])
        se = np.array([[0.0, 1e-12, 0.123456789123], [1e-7, 0.1, 0.2]])
        with tempfile.TemporaryDirectory() as dr:
            ordered = Path(dr) / "frequencies.P"
            utils.saveP(ordered, P, chunk=17)
            np.testing.assert_allclose(np.loadtxt(ordered), P, atol=5e-11, rtol=0.0)

            for save, head in ((utils.saveP, ("SNP", "A1", "A2")), (utils.saveQ, ("FID", "IID"))):
                rows = [tuple(f"{key}α{i}" for key in head) for i in range(len(x))]
                fmt = "\t".join([defaults.OUTPUT_FORMAT] * x.shape[1]) + "\n"
                ref = "\t".join((*head, "POP1", "POP2", "POP3")) + "\n"
                ref += "".join("\t".join(row) + "\t" + fmt % tuple(a) for row, a in zip(rows, x))
                expected = Path(dr) / "reference.txt"
                expected.write_text(ref, encoding="utf-8")
                for chunk in (7, 65_536):
                    with self.subTest(writer=save.__name__, chunk=chunk):
                        path = Path(dr) / "matrix.txt"
                        save(path, x, rows=iter(rows), chunk=chunk)
                        self.assertEqual(path.read_bytes(), expected.read_bytes())

            for ext, mat, save, head in (
                ("Q", q, utils.saveQ, ("FID", "IID")),
                ("P", p, utils.saveP, ("SNP", "A1", "A2")),
                ("Q_se", se, utils.saveQ, ("FID", "IID")),
            ):
                for info in (False, True):
                    with self.subTest(matrix=ext, annotated=info):
                        rows = [tuple(f"{key}{i}" for key in head) for i in range(len(mat))]
                        pth = Path(dr) / f"matrix.{ext}"
                        save(pth, mat, rows=iter(rows) if info else None, chunk=1)
                        lines = pth.read_text().splitlines()
                        n = len(head) if info else 0
                        self.assertEqual(len(lines), len(mat) + info)
                        if info:
                            self.assertEqual(lines[0].split(), [*head, "POP1", "POP2", "POP3"])
                            self.assertEqual(
                                [line.split()[:n] for line in lines[1:]], list(map(list, rows))
                            )
                        self.assertTrue(all(len(line.split()) == n + 3 for line in lines[info:]))
                        actual = np.loadtxt(
                            pth, skiprows=int(info), usecols=range(n, n + 3), ndmin=2
                        )
                        np.testing.assert_allclose(actual, mat, atol=5e-11, rtol=0.0)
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


### Check fixed-point rounding and general-format fallback
class WriterTest(unittest.TestCase):
    def checkText(self, x):
        for sep in (" ", "\t"):
            fmt = sep.join(["%.10f"] * x.shape[1]) + "\n"
            want = (fmt * len(x)) % tuple(x.flat)
            with self.subTest(sep=sep, shape=x.shape):
                self.assertEqual("".join(utils._matrixText(x, sep, 65_536)), want)
                if shared.FIXED_TEXT:
                    self.assertEqual(shared.fixedText(x, sep == "\t"), want)

    def test_fixed_text_preserves_half_even_ties_and_neighbors(self):
        x = np.arange(2049, dtype=np.float64) / 2048
        x = np.column_stack((np.nextafter(x, 0), x, np.nextafter(x, 1)))
        x.flags.writeable = False
        self.checkText(x)

    def test_fixed_text_preserves_double_payloads_and_bounded_batches(self):
        rng = np.random.default_rng(1409)
        bits = rng.integers(0, 0x3FF0000000000001, (1537, 7), dtype=np.uint64)
        x = bits.view(np.float64)
        x[::3] = rng.uniform(0, 1, x[::3].shape)
        self.checkText(x)

        big = np.full((65_536, 7), 0.25)
        parts = list(utils._matrixText(big, " ", 65_536))
        self.assertEqual(sum(t.count("\n") for t in parts), len(big))
        self.assertLessEqual(max(map(len, parts)), 4 << 20)
        self.assertIsNone(shared.fixedText(np.empty((0, 7))))
        self.assertIsNone(shared.fixedText(np.empty((3, 0))))

    def test_fixed_text_falls_back_without_changing_general_output(self):
        x = np.array([[0.0, -0.0, -1.0], [np.inf, -np.inf, np.nan], [1.1, 1e200, 1e-300]])
        self.assertIsNone(shared.fixedText(x))
        with patch.object(shared, "fixedText", wraps=shared.fixedText) as call:
            fmt = "%.10f %.10f %.10f\n"
            self.assertEqual("".join(utils._matrixText(x, " ", 2)), (fmt * 3) % tuple(x.flat))
            self.assertEqual(call.call_count, 2 if shared.FIXED_TEXT else 0)
        with np.errstate(over="ignore"):
            small = x.astype(np.float32)
        for arr in (small, x[:, ::-1]):
            with self.subTest(dtype=arr.dtype, strides=arr.strides):
                self.assertEqual(
                    "".join(utils._matrixText(arr, " ", 2)), (fmt * 3) % tuple(arr.flat)
                )
        y = np.array([[0.2, 0.8]])
        with patch.object(defaults, "OUTPUT_FORMAT", "%.3e"):
            self.assertEqual("".join(utils._matrixText(y, " ", 2)), "2.000e-01 8.000e-01\n")

    def test_fixed_annotated_text_and_raw_src_match_python_exactly(self):
        rng = np.random.default_rng(1433)
        M = 1280
        X = rng.uniform(0.0, 1.0, (M, 4))
        X[0] = [0.0, 1.0, 0.12345678905, 0.99999999995]
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            p1, p2 = root / "chr1", root / "chr2"
            fam_lines = [f"Fam_{i}  Ind_{i}\t0 0 0 -9\n" for i in range(M)]
            p1.with_suffix(".fam").write_text("".join(fam_lines), encoding="utf-8")
            p2.with_suffix(".fam").write_text("".join(fam_lines), encoding="utf-8")
            # Omit trailing newline on chr1.bim to verify clean multi-file fallback parity
            bim1 = [f"1 rs{i} 0 {i + 1} a c\n" for i in range(600)]
            bim1[-1] = bim1[-1].rstrip("\n")
            bim2 = [f"2 rs{i} 0 {i + 1} g t\n" for i in range(600, M)]
            p1.with_suffix(".bim").write_text("".join(bim1), encoding="utf-8")
            p2.with_suffix(".bim").write_text("".join(bim2), encoding="utf-8")
            meta_bytes = "".join(f"rs{i}\ta\tc\n" for i in range(M)).encode("ascii")

            for chunk in (17, 65_536):
                q_fast, q_ref = root / "q_fast.Q", root / "q_ref.Q"
                utils.saveQ(q_fast, X, chunk=chunk, raw_src=("fam", p1))
                utils.saveQ(q_ref, X, rows=utils.sampleRows(bfile=p1), chunk=chunk)
                self.assertEqual(q_fast.read_bytes(), q_ref.read_bytes())

                p_fast, p_ref = root / "p_fast.P", root / "p_ref.P"
                utils.saveP(p_fast, X, chunk=chunk, raw_src=("bim", (p1, p2)))
                utils.saveP(p_ref, X, rows=utils.variantRows(bfile=(p1, p2)), chunk=chunk)
                self.assertEqual(p_fast.read_bytes(), p_ref.read_bytes())

                m_fast, m_ref = root / "m_fast.P", root / "m_ref.P"
                with patch.object(
                    shared, "fixedAnnotatedText", wraps=shared.fixedAnnotatedText
                ) as spy:
                    utils.saveP(m_fast, X, chunk=chunk, raw_src=("meta", BytesIO(meta_bytes)))
                if shared.FIXED_TEXT:
                    self.assertGreater(spy.call_count, 0)
                utils.saveP(m_ref, X, rows=utils.variantRows(meta=BytesIO(meta_bytes)), chunk=chunk)
                self.assertEqual(m_fast.read_bytes(), m_ref.read_bytes())

            # Non-ASCII, control characters, -0.0, out-of-range, and float32 fall back cleanly
            edge = np.array([[0.0, -0.0], [1.25, 0.5]])
            p3 = root / "edge"
            p3.with_suffix(".fam").write_text(
                "Fα I1 0 0 0 -9\nF2\x1cI2 0 0 0 -9\n", encoding="utf-8"
            )
            p3.with_suffix(".bim").write_text("1 rsα 0 1 a c\n1 rs2 0 2 g t\n", encoding="utf-8")
            # Direct fixedAnnotatedText covers modes 0/1/2, CRLF, no final newline, and guards
            unit = np.array([[0.25, 0.75], [0.5, 0.5]])
            if shared.FIXED_TEXT:
                want_var = (
                    "rs1\tA\tC\t0.2500000000\t0.7500000000\nrs2\tG\tT\t0.5000000000\t0.5000000000\n"
                )
                self.assertEqual(
                    shared.fixedAnnotatedText("F1 I1 0 0 0 -9\r\nF2 I2 0 0 0 -9", unit, 0),
                    "F1\tI1\t0.2500000000\t0.7500000000\nF2\tI2\t0.5000000000\t0.5000000000\n",
                )
                self.assertEqual(
                    shared.fixedAnnotatedText("1 rs1 0 1 a c\r\n1 rs2 0 2 g t", unit, 1), want_var
                )
                self.assertEqual(
                    shared.fixedAnnotatedText("rs1\tA\tC\r\nrs2\tG\tT", unit, 2), want_var
                )
            for bad_args in (
                ("F1 I1\nF2 I2\n", unit, -1),
                ("F1 I1\nF2 I2\n", unit, 3),
                ("", np.empty((0, 2)), 0),
                ("F1 I1\n\nF2 I2\n", unit, 0),
                ("F1 I1\n", unit, 0),
            ):
                self.assertIsNone(shared.fixedAnnotatedText(*bad_args))
            self.assertIsNone(shared.fixedAnnotatedText("Fα I1\nF2 I2\n", edge[:2, :2], 0))
            self.assertIsNone(
                shared.fixedAnnotatedText("F1\x1cI1\nF2 I2\n", np.full((2, 2), 0.5), 0)
            )
            self.assertIsNone(shared.fixedAnnotatedText("F1 I1\nF2 I2\n", edge, 0))
            for arr in (edge, edge.astype(np.float32)):
                qf, qr = root / "ef.Q", root / "er.Q"
                utils.saveQ(qf, arr, raw_src=("fam", p3))
                utils.saveQ(qr, arr, rows=utils.sampleRows(bfile=p3))
                self.assertEqual(qf.read_bytes(), qr.read_bytes())
                pf, pr = root / "epf.P", root / "epr.P"
                utils.saveP(pf, arr, raw_src=("bim", p3))
                utils.saveP(pr, arr, rows=utils.variantRows(bfile=p3))
                self.assertEqual(pf.read_bytes(), pr.read_bytes())
            meta_u8 = "rsα\ta\tc\nrs2\tg\tt\n".encode("utf-8")
            mf, mr = root / "emf.P", root / "emr.P"
            utils.saveP(mf, np.full((2, 2), 0.25), raw_src=("meta", BytesIO(meta_u8)))
            utils.saveP(mr, np.full((2, 2), 0.25), rows=utils.variantRows(meta=BytesIO(meta_u8)))
            self.assertEqual(mf.read_bytes(), mr.read_bytes())

            # Malformed lines, row mismatches, and atomic preservation on failure
            keep = root / "keep.P"
            keep.write_text("unchanged\n")
            bad = root / "bad"
            bad.with_suffix(".fam").write_text("F1 I1\nONLYONE\n")
            with self.assertRaisesRegex(ValueError, "Invalid FAM row 2"):
                utils.saveQ(keep, np.full((2, 2), 0.5), raw_src=("fam", bad))
            bad.with_suffix(".bim").write_text("1 rs1 0 1 A C\n1 rs2 0 2\n")
            with self.assertRaisesRegex(ValueError, "Invalid BIM row 2"):
                utils.saveP(keep, np.full((2, 2), 0.5), raw_src=("bim", bad))
            with self.assertRaisesRegex(ValueError, "Invalid cached Beagle marker row 2"):
                utils.saveP(
                    keep, np.full((2, 2), 0.5), raw_src=("meta", BytesIO(b"r1 A C\nr2 A C EXTRA\n"))
                )
            bad.with_suffix(".bim").write_text("1 rs1 0 1 A C\n1 rs2 0 2 A C\n1 rs3 0 3 A C\n")
            with self.assertRaisesRegex(ValueError, "metadata do not match"):
                utils.saveP(keep, np.full((2, 2), 0.5), raw_src=("bim", bad))
            bad.with_suffix(".bim").write_text("1 rs1 0 1 A C\n1 rs2 0 2 A C\nBAD\n")
            with self.assertRaisesRegex(ValueError, "Invalid BIM row 3"):
                utils.saveP(keep, np.full((2, 2), 0.5), raw_src=("bim", bad))
            with self.assertRaisesRegex(ValueError, "not both"):
                utils.saveQ(keep, np.full((2, 2), 0.5), rows=[("F1", "I1")], raw_src=("fam", bad))
            self.assertEqual(keep.read_text(), "unchanged\n")


if __name__ == "__main__":
    unittest.main()
