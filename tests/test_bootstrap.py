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
    loadCupy,
    makeFixture,
    makeLikelihoodFixture,
    packGenotypes,
    writePlink,
)

from fastmixture2 import fastmixture2 as app
from fastmixture2 import functions, gpu, kernels, utils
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

    def test_weighted_likelihood_matches_repeated_markers(self):
        called, G, P, Q = makeLikelihoodFixture(M=37, N=13)
        called[0, 0] = 9
        u, w = functions.bootWeights(37, 7, np.random.default_rng(8431))
        s = np.repeat(u, w)
        for data in (called, packGenotypes(called), G):
            with self.subTest(likelihood=kernels.isLikelihood(data), packed=kernels.isPacked(data)):
                dup = kernels.likelihoodData(G["data"][s].copy()) if data is G else called[s].copy()
                L_ref = kernels.loglikeMissing(dup, P[s].copy(), Q)
                self.assertAlmostEqual(kernels.loglikeWeighted(data, P, Q, u, w), L_ref, places=9)

    def test_bootstrap_rejects_unsafe_acceleration_and_retains_unused_rows(self):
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
                    p1, p2, q1, q2 = (
                        np.empty_like(P),
                        np.empty_like(P),
                        np.empty_like(Q),
                        np.empty_like(Q),
                    )
                    with patch.object(kernels, "loglikeWeighted", side_effect=scores):
                        L = functions._bootstrapStep(
                            G,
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
                            int(w.sum()),
                            -100.0,
                            fixed,
                        )
                    np.testing.assert_array_equal(p[1::2], P[1::2])
                    if not np.isfinite(scores[0]) or scores[0] < -100:
                        self.assertEqual(L, -100.0)
                        np.testing.assert_array_equal(p, P)
                        np.testing.assert_array_equal(q, Q)
                    elif len(scores) == 3:
                        self.assertEqual(L, -80.0)
                        np.testing.assert_array_equal(q, q2)
                        np.testing.assert_array_equal(p[u], P[u] if fixed else p2[u])
                    else:
                        self.assertEqual(L, -90.0)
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
        se = {}
        for n_it in (3, 30):
            run = {"boot": B, "block": 11, "fixed": True, "boot_iter": n_it}
            with redirect_stdout(StringIO()):
                se[n_it] = functions.bootRun(
                    packGenotypes(called), P, Q, None, np.random.default_rng(seed), run
                )
        np.testing.assert_allclose(se[3], se_ref, atol=1e-5, rtol=2e-3)
        np.testing.assert_allclose(se[30], se_ref, atol=1e-7, rtol=1e-6)
        self.assertLessEqual(np.linalg.norm(se[30] - se_ref), np.linalg.norm(se[3] - se_ref))


### Check weighted maps, safeguards and online CUDA uncertainty
class CudaBootstrapTest(unittest.TestCase):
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

        def upload(x):
            if x is G["data"]:
                raise MemoryError("resident data")
            return np.asarray(x)

        def indices(n, dtype):
            seen.append(n)
            if n > 3:
                raise MemoryError("tile indices")
            return np.arange(n, dtype=dtype)

        cp = SimpleNamespace(
            cuda=cuda,
            empty=np.empty,
            empty_like=np.empty_like,
            zeros_like=np.zeros_like,
            asarray=upload,
            arange=indices,
            uint32=np.uint32,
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

    def test_cuda_bootstrap_keeps_the_best_finite_proposal(self):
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
                        self.assertEqual(gpu._bootStep(D, -100.0), want)
                    np.testing.assert_array_equal(D["Q"], accepted)
                    np.testing.assert_array_equal(D["P"], 0 if fixed else accepted)

    def test_cuda_weighted_maps_and_refits_match_cpu_when_available(self):
        cp = loadCupy()
        rng = np.random.default_rng(918)
        M, N = 37, 19
        geno = rng.integers(0, 3, (M, N), dtype=np.uint8)
        geno[::7, ::5] = 9
        gl = rng.dirichlet([0.2, 0.5, 0.3], (M, N)).astype(np.float32)
        gl[::7, ::5] = np.float32(1.0 / 3.0)
        gl[1, :3] = [[0, 0, 1], [1, 0, 0], [1e-30, 1, 0]]
        u, w = functions.bootWeights(M, 4, rng)
        for G in (packGenotypes(geno), kernels.likelihoodData(gl)):
            for K in (2, 3, 8, 16):
                P = rng.uniform(0.05, 0.95, (M, K))
                Q = rng.dirichlet(np.ones(K), N)
                for fixed in (False, True):
                    p_ref, q_ref = P.copy(), Q.copy()
                    L_ref = bootstrapStep(G, p_ref, q_ref, u, w, fixed)
                    p1, q1, t = np.empty_like(P), np.empty_like(Q), np.zeros_like(Q)
                    if fixed:
                        kernels.stepBatchW(G, P, Q, t, u, w)
                    else:
                        kernels.batchW(G, P, p1, Q, t, u, w)
                    kernels.accelQ(Q, q1, t, M)
                    for stream in (False, True):
                        with self.subTest(
                            gl=kernels.isLikelihood(G), K=K, fixed=fixed, stream=stream
                        ):
                            run = {"fixed": fixed}
                            if stream:
                                run["boot_bytes"] = 5 * G["data"][0].nbytes
                            D = gpu._bootBackend(cp, np, G, P, Q, None, run)
                            self.assertEqual("G" in D, not stream)
                            D["u"] = u
                            if "s" in D:
                                D["s"][: len(u)].set(u)
                            D["w"][: len(u)].set(w)
                            p = D["P"][: len(u)]
                            p.set(P[u])
                            cp.copyto(D["Q"], D["Q0"])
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
                            self.assertAlmostEqual(
                                L0, kernels.loglikeWeighted(G, P, Q, u, w), places=9
                            )
                            L = gpu._bootStep(D, L0)
                            self.assertGreaterEqual(L, L0)
                            self.assertAlmostEqual(L, L_ref, places=8)
                            np.testing.assert_allclose(
                                cp.asnumpy(p), p_ref[u], atol=2e-10, rtol=2e-10
                            )
                            np.testing.assert_allclose(
                                cp.asnumpy(D["Q"]), q_ref, atol=2e-10, rtol=2e-10
                            )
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
                            np.testing.assert_allclose(se, ref, atol=2e-8, rtol=2e-7)
                            np.testing.assert_array_equal(se[:3], 0)
                            np.testing.assert_array_equal(P, p0)
                            np.testing.assert_array_equal(Q, q0)
        gpu._releaseCuda(cp)


if __name__ == "__main__":
    unittest.main()
