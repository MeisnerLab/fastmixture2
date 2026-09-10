"""Regression tests for optimizers."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import assertValid, makeFixture, packGenotypes

from fastmixture2 import defaults, functions, kernels, shared, sqp
from fastmixture2.kernels import packedGenotypes, preferStreamedQ

M, N, K, G, P, Q, BLOCK = makeFixture()


### Check optimizers
class OptimizersTest(unittest.TestCase):
    def test_simplex_basis_is_symmetric_and_orthogonal(self):
        for k in (2, 3, 5, 16, defaults.SQP_MAX_COMPONENTS):
            B = functions.simplexBasis(k)
            self.assertTrue(B.flags.c_contiguous)
            np.testing.assert_allclose(B, B.T, atol=2e-15)
            np.testing.assert_allclose(B.T @ B, np.eye(k), atol=1e-14)
            np.testing.assert_allclose(B[:, 0], -1.0 / np.sqrt(k), atol=2e-16)

    def test_production_streaming_q_dispatch_targets_large_or_mapped_panels(self):
        below = packedGenotypes(np.zeros((1, 500), dtype=np.uint8), 1_999)
        threshold = packedGenotypes(np.zeros((1, 500), dtype=np.uint8), 2_000)
        mapped = packedGenotypes(np.zeros((1, 1), dtype=np.uint8), 4, mapped=True)
        self.assertFalse(preferStreamedQ(np.zeros((1, 2000), dtype=np.uint8)))
        self.assertFalse(preferStreamedQ(below))
        self.assertTrue(preferStreamedQ(threshold))
        self.assertTrue(preferStreamedQ(mapped))

    def test_hybrid_cpu_dispatches_directly_above_full_map_crossover(self):
        p = P.copy()
        q = Q.copy()
        q_nrm = np.full(N, 2.0 * M)
        expected = {"like": -123.0, "iter": 2, "conv": True}
        run = {"iter": 2, "tole": 1e-9, "check": 5, "batches": 32}
        with (
            patch.object(defaults, "FULL_MAP_CROSSOVER", 0),
            patch.object(
                functions, "batQuasi", side_effect=AssertionError("CPU path entered warm phase")
            ) as warm,
            patch.object(functions, "sqpRun", return_value=expected) as mocked,
        ):
            res = functions.hybridRun(G, p, q, q_nrm, None, np.random.default_rng(4), run)
        self.assertIs(res, expected)
        warm.assert_not_called()
        mocked.assert_called_once()
        self.assertIs(mocked.call_args.kwargs["L0"], None)

    def test_packed_mini_batch_qn_matches_decoded_path(self):
        packed = packGenotypes(G)
        dec = (
            P.copy(),
            Q.copy(),
            np.zeros_like(Q),
            np.empty_like(P),
            np.empty_like(P),
            np.empty_like(Q),
            np.empty_like(Q),
        )
        pack = tuple(x.copy() for x in dec)
        functions.batQuasi(G, *dec, BLOCK, None)
        functions.batQuasi(packed, *pack, BLOCK, None)
        for x, y in zip(pack, dec, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-12)

    def test_packed_sqp_matches_decoded_sqp(self):
        missing = G.copy()
        missing[::13, ::7] = 9
        for geno in (G, missing):
            packed = packGenotypes(geno)
            p_decoded = np.empty_like(P)
            q_decoded = np.empty_like(Q)
            p_packed = np.empty_like(P)
            q_packed = np.empty_like(Q)
            functions.sqpMap(geno, P, Q, p_decoded, q_decoded, functions.sqpState(P, Q, 47, 11))
            functions.sqpMap(packed, P, Q, p_packed, q_packed, functions.sqpState(P, Q, 47, 11))
            np.testing.assert_allclose(p_packed, p_decoded, atol=1e-12)
            np.testing.assert_allclose(q_packed, q_decoded, atol=1e-12)

    def test_marker_major_streaming_q_sqp_matches_chunked_packed_sqp(self):
        geno = G.copy()
        geno[::13, ::7] = 9
        packed = packGenotypes(geno)
        p_chunked, q_chunked = np.empty_like(P), np.empty_like(Q)
        p_streamed, q_streamed = np.empty_like(P), np.empty_like(Q)
        functions.sqpMap(packed, P, Q, p_chunked, q_chunked, functions.sqpState(P, Q, 47, 11))
        functions.sqpMap(
            packed, P, Q, p_streamed, q_streamed, functions.sqpState(P, Q, 47, 11, stream_q=True)
        )
        np.testing.assert_allclose(p_streamed, p_chunked, atol=1e-12)
        np.testing.assert_allclose(q_streamed, q_chunked, atol=1e-12)

    def test_specialized_sqp_statistics_match_all_genotype_layouts(self):
        rng = np.random.default_rng(409)
        markers, samples = 23, 19
        geno = rng.integers(0, 3, (markers, samples), dtype=np.uint8)
        geno[::5, ::4] = 9
        packed = packGenotypes(geno)
        for components in (*range(2, 17), 17):
            p = rng.uniform(0.1, 0.9, (markers, components))
            q = rng.dirichlet(np.ones(components), samples)
            expected_p = np.empty_like(p)
            expected_q = np.empty_like(q)
            packed_p = np.empty_like(p)
            packed_q = np.empty_like(q)
            stream_p = np.empty_like(p)
            stream_q = np.empty_like(q)
            functions.sqpMap(
                geno, p, q, expected_p, expected_q, functions.sqpState(p, q, markers, samples)
            )
            functions.sqpMap(packed, p, q, packed_p, packed_q, functions.sqpState(p, q, markers, 7))
            functions.sqpMap(
                packed,
                p,
                q,
                stream_p,
                stream_q,
                functions.sqpState(p, q, markers, 7, stream_q=True),
            )
            np.testing.assert_allclose(packed_p, expected_p, atol=2e-12)
            np.testing.assert_allclose(packed_q, expected_q, atol=2e-12)
            np.testing.assert_allclose(stream_p, expected_p, atol=2e-12)
            np.testing.assert_allclose(stream_q, expected_q, atol=2e-12)

    def test_mixed_cpu_p_statistics_match_exact_map_for_supported_k(self):
        rng = np.random.default_rng(419)
        markers, samples = 31, 37
        geno = rng.integers(0, 3, (markers, samples), dtype=np.uint8)
        geno[::7, ::6] = 9
        packed = packGenotypes(geno)
        for components in (*range(2, 17), 17):
            p = rng.uniform(0.1, 0.9, (markers, components))
            q = rng.dirichlet(np.ones(components), samples)
            exact_p, exact_q = np.empty_like(p), np.empty_like(q)
            mixed_p, mixed_q = np.empty_like(p), np.empty_like(q)
            functions.sqpMap(packed, p, q, exact_p, exact_q, functions.sqpState(p, q, markers, 11))
            functions.sqpMap(
                packed,
                p,
                q,
                mixed_p,
                mixed_q,
                functions.sqpState(p, q, markers, 11, p32=True),
                p32=True,
                p_block=13,
            )
            np.testing.assert_array_equal(mixed_q, exact_q)
            np.testing.assert_allclose(mixed_p, exact_p, atol=3e-5)
            assertValid(mixed_p, mixed_q)

    def test_mixed_cpu_pq_statistics_match_exact_map_for_supported_k(self):
        rng = np.random.default_rng(421)
        markers, samples = 31, 37
        geno = rng.integers(0, 3, (markers, samples), dtype=np.uint8)
        geno[::7, ::6] = 9
        packed = packGenotypes(geno)
        for components in range(2, 17):
            p = rng.uniform(0.1, 0.9, (markers, components))
            q = rng.dirichlet(np.ones(components), samples)
            exact_p, exact_q = np.empty_like(p), np.empty_like(q)
            functions.sqpMap(packed, p, q, exact_p, exact_q, functions.sqpState(p, q))
            for stream in (False, True):
                mixed_p, mixed_q = np.empty_like(p), np.empty_like(q)
                state = functions.sqpState(p, q, markers, 11, stream_q=stream, p32=True, q32=True)
                functions.sqpMap(
                    packed,
                    p,
                    q,
                    mixed_p,
                    mixed_q,
                    state,
                    p32=True,
                    p_block=13,
                    q32=True,
                    q_block=13,
                )
                np.testing.assert_allclose(mixed_p, exact_p, atol=3e-5)
                np.testing.assert_allclose(mixed_q, exact_q, atol=3e-5)
                assertValid(mixed_p, mixed_q)

    def test_marker_major_sqp_automatically_sample_shards_under_memory_bound(self):
        packed = packGenotypes(G)
        expected_p, actual_p = np.empty_like(P), np.empty_like(P)
        expected_q, actual_q = np.empty_like(Q), np.empty_like(Q)
        full = functions.sqpState(P, Q, M, N, stream_q=True)
        functions.sqpMap(packed, P, Q, expected_p, expected_q, full)

        bytes_per_sample = (K * K + K) * 8
        with patch.object(defaults, "SQP_STREAM_WORKSPACE_BYTES", 11 * bytes_per_sample):
            sharded = functions.sqpState(P, Q, M, N, stream_q=True)
        self.assertEqual(sharded["n"], 11)
        functions.sqpMap(packed, P, Q, actual_p, actual_q, sharded)
        np.testing.assert_allclose(actual_p, expected_p, atol=1e-12)
        np.testing.assert_allclose(actual_q, expected_q, atol=1e-12)

        bytes_per_sample = (K * K + K) * 12
        with patch.object(defaults, "SQP_STREAM_WORKSPACE_BYTES", 11 * bytes_per_sample):
            mixed = functions.sqpState(P, Q, M, N, stream_q=True, q32=True)
        self.assertEqual(mixed["n"], 11)
        functions.sqpMap(packed, P, Q, actual_p, actual_q, mixed, q32=True)
        np.testing.assert_allclose(actual_p, expected_p, atol=3e-5)
        np.testing.assert_allclose(actual_q, expected_q, atol=3e-5)

    def test_sqp_map_improves_likelihood_and_preserves_constraints(self):
        p, q = P.copy(), Q.copy()
        p_next, q_next = np.empty_like(p), np.empty_like(q)
        before = shared.loglike(G, p, q)
        functions.sqpMap(G, p, q, p_next, q_next, functions.sqpState(p, q, 64, 13))
        assertValid(p_next, q_next)
        self.assertGreaterEqual(shared.loglike(G, p_next, q_next), before)

    def test_sqp_stack_capacity_matches_public_limit(self):
        k = defaults.SQP_MAX_COMPONENTS
        self.assertEqual(sqp.COMPILED_MAX_COMPONENTS, k)
        geno = np.array([[0], [2]], dtype=np.uint8)
        p = np.full((2, k), 0.5)
        q = np.full((1, k), 1.0 / k)
        q_next = np.empty_like(q)
        state = functions.sqpState(p, q, 2, 1)
        sqp.updateQ(geno, q, q_next, p, state["hq"], state["gq"], state["B"], 0)
        self.assertTrue(np.all(np.isfinite(q_next)))
        np.testing.assert_allclose(q_next.sum(axis=1), 1.0, atol=1e-12)

        q = np.full((1, k + 1), 1.0 / (k + 1))
        try:
            functions.sqpState(np.full((2, k + 1), 0.5), q, 2, 1)
        except ValueError:
            pass
        else:
            raise AssertionError("SQP accepted more components than its fixed stack capacity")

    def test_chunked_sqp_matches_single_workspace(self):
        p1, q1 = np.empty_like(P), np.empty_like(Q)
        p2, q2 = np.empty_like(P), np.empty_like(Q)
        functions.sqpMap(G, P, Q, p1, q1, functions.sqpState(P, Q, M, N))
        functions.sqpMap(G, P, Q, p2, q2, functions.sqpState(P, Q, 47, 11))
        np.testing.assert_allclose(p1, p2, atol=1e-12)
        np.testing.assert_allclose(q1, q2, atol=1e-12)

    def test_sqp_run_returns_monotone_best_estimate(self):
        p, q = P.copy(), Q.copy()
        before = shared.loglike(G, p, q)
        res = functions.sqpRun(
            G,
            p,
            q,
            np.full(N, 2.0 * M),
            None,
            {"iter": 3, "tole": 0.0, "check": 10, "m_chunk": 64, "n_chunk": 13},
        )
        self.assertGreaterEqual(res["like"], before)
        assertValid(p, q)

    def test_cpu_optimizer_validates_parameter_boundaries(self):
        run = {"iter": 1, "tole": 0.0, "check": 10, "quiet": True}
        q_nrm = np.full(N, 2.0 * M)
        bad_q = Q.copy()
        bad_q[0, 0] += 0.1
        states = (
            (P[:-1].copy(), Q.copy(), q_nrm, None),
            (P.copy(), Q.astype(np.float32), q_nrm, None),
            (P.copy(), bad_q, q_nrm, None),
            (P.copy(), Q.copy(), q_nrm[:-1], None),
            (P.copy(), Q.copy(), q_nrm, np.zeros(N, dtype=np.int64)),
        )
        for p, q, nrm, y in states:
            try:
                functions.sqpRun(G, p, q, nrm, y, run)
            except ValueError:
                pass
            else:
                raise AssertionError("CPU SQP accepted a malformed optimizer state")

    def test_sqp_stall_uses_exact_scalar_fallback(self):
        geno = np.array(
            [
                [9, 2, 9, 0, 9, 9, 1, 9],
                [9, 0, 0, 1, 0, 0, 2, 1],
                [2, 1, 1, 1, 9, 2, 0, 2],
                [0, 1, 1, 1, 9, 0, 0, 9],
                [1, 0, 0, 1, 0, 9, 0, 9],
            ],
            dtype=np.uint8,
        )
        p = np.array(
            [
                [0.3886746589594906, 0.6704513453532449],
                [0.5372291694905960, 0.21224210330498383],
                [0.7357506862806157, 0.6434811326395707],
                [0.7764245858531843, 0.13432479956847557],
                [0.6241511785339199, 0.2777060458363817],
            ]
        )
        q = np.array(
            [
                [0.1592215285, 0.8407784715],
                [0.0772183626, 0.9227816374],
                [0.1416670283, 0.8583329717],
                [0.4719536609, 0.5280463391],
                [0.0246372920, 0.9753627080],
                [0.3639830131, 0.6360169869],
                [0.4969342691, 0.5030657309],
                [0.1138774428, 0.8861225572],
            ]
        )
        q_nrm = 2.0 * np.sum(geno != 9, axis=0)
        before = kernels.loglikeMissing(geno, p, q)
        res = functions.sqpRun(
            geno, p, q, q_nrm, None, {"iter": 1, "tole": 0.0, "check": 10, "quiet": True}, L0=before
        )
        self.assertGreaterEqual(res["like"], before + 1.0)
        np.testing.assert_almost_equal(res["like"], kernels.loglikeMissing(geno, p, q), decimal=10)
        assertValid(p, q)

    def test_projection_sqp_stall_uses_fixed_p_fallback(self):
        p, q = P.copy(), Q.copy()
        expected_p = p.copy()
        before = kernels.loglike(G, p, q)

        ### Return one unchanged quadratic proposal
        def stalled(_g, p0, q0, _p1, _p2, q1, _q2, *_args, **_kwargs):
            q1[:] = q0
            return p0, q1, before

        with patch.object(functions, "_sqpCandidate", side_effect=stalled):
            res = functions.sqpRun(
                G,
                p,
                q,
                np.full(N, 2.0 * M),
                None,
                {"iter": 1, "tole": 0.0, "check": 10, "quiet": True},
                L0=before,
                fixed=True,
            )
        np.testing.assert_array_equal(p, expected_p)
        self.assertGreaterEqual(res["like"], before)
        np.testing.assert_almost_equal(res["like"], kernels.loglike(G, p, q), decimal=10)

    def test_supervised_sqp_stall_uses_scalar_fallback(self):
        p, q = P.copy(), Q.copy()
        y = np.zeros(N, dtype=np.uint8)
        y[:6] = np.resize(np.arange(1, K + 1, dtype=np.uint8), 6)
        kernels.superQ(q, y)
        expected = q[y > 0].copy()
        before = kernels.loglike(G, p, q)

        ### Return one unchanged quadratic proposal
        def stalled(_g, p0, q0, p1, _p2, q1, _q2, *_args, **_kwargs):
            p1[:] = p0
            q1[:] = q0
            return p1, q1, before

        with patch.object(functions, "_sqpCandidate", side_effect=stalled):
            res = functions.sqpRun(
                G,
                p,
                q,
                np.full(N, 2.0 * M),
                y,
                {"iter": 1, "tole": 0.0, "check": 10, "quiet": True},
                L0=before,
            )
        np.testing.assert_array_equal(q[y > 0], expected)
        self.assertGreaterEqual(res["like"], before)
        np.testing.assert_almost_equal(res["like"], kernels.loglike(G, p, q), decimal=10)

    def test_cpu_sqp_uses_eight_approximate_iterations_before_exact_polish(self):
        p, q = P.copy(), Q.copy()
        modes = []

        ### Return one controlled improving SQP state
        def candidate(
            _G,
            p0,
            q0,
            p1,
            _p2,
            q1,
            _q2,
            _S,
            _Z,
            _like,
            L,
            _fixed,
            _y=None,
            p32=False,
            _p_block=defaults.CPU_SQP_SAMPLE_BLOCK,
            q32=False,
            _q_block=defaults.CPU_SQP_MARKER_BLOCK,
            **_kwargs,
        ):
            p1[:] = p0
            q1[:] = q0
            modes.append((p32, q32))
            return p1, q1, L + 1.0

        geno = packGenotypes(G)
        with (
            patch.object(defaults, "FULL_MAP_CROSSOVER", 0),
            patch.object(functions, "_sqpCandidate", side_effect=candidate),
        ):
            functions.sqpRun(
                geno,
                p,
                q,
                np.full(N, 2.0 * M),
                None,
                {"iter": 10, "tole": 0.0, "check": 20, "quiet": True},
                L0=0.0,
            )
        self.assertEqual(modes, [(True, False)] * 8 + [(False, False)] * 2)

    def test_cpu_projection_uses_eight_approximate_q_iterations(self):
        p, q = P.copy(), Q.copy()
        modes = []

        ### Return one controlled improving Q state
        def candidate(
            _G,
            p0,
            q0,
            _p1,
            _p2,
            q1,
            _q2,
            _S,
            _Z,
            _like,
            L,
            _fixed,
            _y=None,
            p32=False,
            _p_block=defaults.CPU_SQP_SAMPLE_BLOCK,
            q32=False,
            _q_block=defaults.CPU_SQP_MARKER_BLOCK,
            **_kwargs,
        ):
            q1[:] = q0
            modes.append((p32, q32))
            return p0, q1, L + 1.0

        with (
            patch.object(defaults, "FULL_MAP_CROSSOVER", 0),
            patch.object(functions, "_sqpCandidate", side_effect=candidate),
        ):
            functions.sqpRun(
                packGenotypes(G),
                p,
                q,
                np.full(N, 2.0 * M),
                None,
                {"iter": 10, "tole": 0.0, "check": 20, "quiet": True},
                L0=0.0,
                fixed=True,
            )
        self.assertEqual(modes, [(False, True)] * 8 + [(False, False)] * 2)

    def test_sqp_zal_proposal_leaves_accepted_state_untouched(self):
        p, q = P.copy(), Q.copy()
        expected_p, expected_q = p.copy(), q.copy()
        p1, p2 = np.empty_like(p), np.empty_like(p)
        q1, q2 = np.empty_like(q), np.empty_like(q)
        formed = functions.sqpZal(
            G, p, q, p1, p2, q1, q2, functions.sqpState(p, q, 64, 13), functions.zalState(p, q)
        )
        self.assertTrue(formed)
        np.testing.assert_array_equal(p, expected_p)
        np.testing.assert_array_equal(q, expected_q)
        assertValid(p1, q1)

    def test_sqp_zal_roundoff_uses_base_map(self):
        p, q = P.copy(), Q.copy()
        p1, p2 = np.empty_like(p), np.empty_like(p)
        q1, q2 = np.empty_like(q), np.empty_like(q)
        S = functions.sqpState(p, q, 64, 13)
        Z = functions.zalState(p, q)
        L = -100.0
        score = MagicMock(side_effect=(np.nextafter(L, np.inf), L + 1.0))
        with patch.object(functions, "sqpZal", return_value=True):
            a, b, val = functions._sqpCandidate(G, p, q, p1, p2, q1, q2, S, Z, score, L, False)
        self.assertIs(a, p2)
        self.assertIs(b, q2)
        self.assertEqual(val, L + 1.0)

    def test_zal_history_uses_memory_bounded_float32_storage(self):
        state = functions.zalState(P, Q, depth=3)
        for name in ("up", "vp", "uq", "vq"):
            self.assertEqual(state[name].dtype, np.float32)

    def test_zal_products_match_float64_contractions(self):
        rng = np.random.default_rng(57)
        up = rng.normal(size=(3, 41)).astype(np.float32)
        vp = rng.normal(size=up.shape).astype(np.float32)
        uq = rng.normal(size=(3, 17)).astype(np.float32)
        vq = rng.normal(size=uq.shape).astype(np.float32)
        A, b = functions._zalProducts(up, vp, uq, vq, 2)
        expected_a = np.zeros((3, 3))
        expected_b = np.zeros(3)
        for u, v in ((up, vp), (uq, vq)):
            u64 = u.astype(float)
            expected_a += u64 @ (u - v).astype(float).T
            expected_b -= u64 @ u[2].astype(float)
        np.testing.assert_allclose(A, expected_a, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(b, expected_b, atol=1e-12, rtol=1e-12)

    def test_zal_correction_matches_direct_contraction(self):
        rng = np.random.default_rng(59)
        x = rng.random((23, K))
        v = rng.normal(0.0, 0.02, (3, *x.shape)).astype(np.float32)
        a = rng.normal(0.0, 0.5, 3)
        d = np.einsum("i,ijk->jk", a.astype(np.float32), v, optimize=False)
        expected = np.clip(x - d, 1e-5, 1.0 - 1e-5)
        functions._zalCorrect(x, v, a)
        np.testing.assert_allclose(x, expected, atol=1e-9, rtol=0.0)

    def test_hybrid_run_preserves_likelihood_and_constraints(self):
        p, q = P.copy(), Q.copy()
        before = shared.loglike(G, p, q)
        res = functions.hybridRun(
            G,
            p,
            q,
            np.full(N, 2.0 * M),
            None,
            np.random.default_rng(71),
            {
                "iter": 3,
                "tole": 0.0,
                "check": 10,
                "batches": 4,
                "hybrid_warm_iterations": 1,
                "hybrid_min_block_markers": 1,
                "m_chunk": 64,
                "n_chunk": 13,
            },
        )
        self.assertGreaterEqual(res["like"], before)
        assertValid(p, q)

    def test_hybrid_warm_phase_uses_contiguous_shuffled_windows(self):
        mapped = packGenotypes(G)
        mapped["mapped"] = True
        for geno in (G, mapped):
            blocks = []

            ### Capture one selected marker window
            def capture(_g, *_args):
                blocks.append(_args[-2].copy())

            with (
                patch.object(functions, "batQuasi", side_effect=capture),
                patch.object(functions.kernels, "loglike", side_effect=(10.0, 11.0)),
                patch.object(
                    functions, "sqpRun", return_value={"like": 11.0, "iter": 0, "conv": True}
                ),
            ):
                functions.hybridRun(
                    geno,
                    P.copy(),
                    Q.copy(),
                    np.full(N, 2.0 * M),
                    None,
                    np.random.default_rng(91),
                    {
                        "iter": 2,
                        "tole": 0.0,
                        "check": 10,
                        "batches": 4,
                        "hybrid_warm_iterations": 1,
                        "hybrid_min_block_markers": 1,
                    },
                )

            self.assertEqual(len(blocks), 4)
            for block in blocks:
                np.testing.assert_array_equal(np.diff(block), 1)
            np.testing.assert_array_equal(np.sort(np.concatenate(blocks)), np.arange(M))

    def test_projection_batch_qn_uses_current_accel_q_api(self):
        q = Q.copy()
        functions.qBatQuasi(
            G, P.copy(), q, np.zeros_like(q), np.empty_like(q), np.empty_like(q), BLOCK
        )
        np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-12)

    def test_projection_sqp_rejects_nonfinite_proposal(self):
        p = P.copy()
        q = Q.copy()
        expected_q = q.copy()

        ### Form one deliberately non-finite proposal
        def nonfinite_proposal(_g, _p, _q, _p1, _p2, q1, q2, *_args):
            q1.fill(np.nan)
            q2.fill(1.0 / q2.shape[1])
            return True

        with (
            patch.object(functions, "sqpZal", nonfinite_proposal),
            patch.object(functions.kernels, "loglike", side_effect=(np.nan, 9.0)),
            patch.object(functions, "_likelihoodQCandidate", return_value=(9.0, False)),
        ):
            res = functions.sqpRun(
                G,
                p,
                q,
                np.full(N, 2.0 * M),
                None,
                {"iter": 2, "tole": 0.0, "check": 10},
                L0=10.0,
                fixed=True,
            )

        self.assertEqual(res["like"], 10.0)
        self.assertEqual(res["status"], "stalled optimization")
        self.assertFalse(res["conv"])
        np.testing.assert_array_equal(q, expected_q)

    def test_projection_uses_monotone_fixed_p_sqp_for_packed_and_decoded(self):
        missing = G.copy()
        missing[::17, ::9] = 9
        q_nrm = 2.0 * np.sum(missing != 9, axis=0)
        res = []
        scores = []
        for geno in (missing, packGenotypes(missing)):
            p = P.copy()
            q = Q.copy()
            expected_p = p.copy()
            before = kernels.loglikeMissing(geno, p, q)
            out = functions.hybridRun(
                geno,
                p,
                q,
                q_nrm,
                None,
                np.random.default_rng(79),
                {
                    "iter": 4,
                    "tole": 0.0,
                    "check": 10,
                    "batches": 4,
                    "hybrid_warm_iterations": 1,
                    "hybrid_min_block_markers": 1,
                    "n_chunk": 13,
                },
                fixed=True,
            )
            np.testing.assert_array_equal(p, expected_p)
            self.assertGreaterEqual(out["like"], before)
            np.testing.assert_almost_equal(
                out["like"], kernels.loglikeMissing(geno, p, q), decimal=9
            )
            assertValid(p, q)
            res.append(q)
            scores.append(out["like"])
        # At the optimum, reduction roundoff can change the last accepted step.
        # Objective agreement is first order in eps; parameter error is sqrt(eps).
        eps = np.finfo(np.float64).eps
        np.testing.assert_allclose(scores[0], scores[1], atol=64 * eps * abs(scores[0]), rtol=0)
        np.testing.assert_allclose(res[0], res[1], atol=8 * np.sqrt(eps), rtol=0)


if __name__ == "__main__":
    unittest.main()
