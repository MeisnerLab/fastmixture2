"""Check bounded BLAS EM maps against independent posterior sums."""

__author__ = "Jonas Meisner"

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import foldMask, makeEmFixture, packGenotypes

from fastmixture2 import defaults, kernels, plink, sqp


### Preserve simultaneous maps, masks and bounded scratch
class CpuEmTest(unittest.TestCase):
    def test_reused_workspace_caps_workers_to_samples(self):
        for kind in ("packed", "likelihood"):
            G, p, q, _ = makeEmFixture(kind, 131, 1, 5)
            state = sqp.emWorkspace(5, len(p), 2)
            if state is None:
                return
            pool, work, _, qc = state
            work = np.empty((2, work.shape[1]))
            for fixed in (False, True):
                with self.subTest(input=kind, fixed=fixed):
                    rp, rt = p.copy(), np.zeros_like(q)
                    if fixed:
                        kernels.stepQ(G, p, q, rt)
                    else:
                        kernels.accelP(G, p, rp, q, rt)
                    out, t = p.copy(), np.zeros_like(q)
                    work.fill(np.nan)
                    gl = kernels.isLikelihood(G)
                    with pool.limit(limits=1, user_api="blas"):
                        sqp.updateEm(
                            None if gl else G["data"],
                            G["data"] if gl else None,
                            p,
                            None if fixed else out,
                            q,
                            t,
                            work,
                            np.empty((1, 1)),
                            qc,
                        )
                    np.testing.assert_allclose(out, rp, atol=3e-12, rtol=3e-12)
                    np.testing.assert_allclose(t, rt, atol=2e-9, rtol=3e-12)

    def test_reduction_ignores_workers_removed_by_openmp_limits(self):
        code = """
from fastmixture2.main import setThreads
setThreads(4)
import numpy as np
from fastmixture2 import kernels, sqp
rng = np.random.default_rng(71)
G = kernels.packedGenotypes(np.zeros((8192, 17), np.uint8), 67)
p = rng.uniform(0.1, 0.9, (8192, 5))
q = rng.dirichlet(np.ones(5), 67)
rp, rt = p.copy(), np.zeros_like(q)
kernels.accelP(G, p, rp, q, rt)
state = sqp.emWorkspace(5, len(p), len(q))
if state is not None:
    pool, work, sums, qc = state
    assert len(work) > 1 and sums.shape[1] > len(q)
    sums.fill(np.nan)
    out, t = p.copy(), np.zeros_like(q)
    with pool.limit(limits=1, user_api="blas"):
        sqp.updateEm(G["data"], None, p, out, q, t, work, sums, qc)
    np.testing.assert_allclose(out, rp, atol=3e-12, rtol=3e-12)
    np.testing.assert_allclose(t, rt, atol=2e-9, rtol=3e-12)
"""
        env = {**os.environ, "OMP_THREAD_LIMIT": "1", "OMP_DYNAMIC": "FALSE"}
        env["PYTHONPATH"] = str(Path(kernels.__file__).resolve().parents[1])
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_blas_maps_match_extended_precision_posteriors(self):
        m, n = 131, 137
        for k in (5, 128):
            G, p, q, rng = makeEmFixture("packed", m, n, k)
            x = rng.integers(0, 3, (m, n), dtype=np.uint8)
            x[2], x[:, 3] = 9, 9
            L = rng.random((m, n, 3)).astype(np.float32)
            L /= L.sum(axis=2, keepdims=True)
            L[2], L[:, 3] = np.float32(1 / 3), np.float32(1 / 3)
            p[0], p[1] = 1e-5, 1.0 - 1e-5
            q = rng.multinomial(128, np.full(k, 1 / k), n).astype(float) / 128
            q[:k] = np.eye(k)
            p.flags.writeable = q.flags.writeable = False
            pp, qq = p.astype(np.longdouble), q.astype(np.longdouble)
            ids = np.array([31, 0, 5, 7, 1, 2], np.uint32)
            weights = np.array([2, 0, 3, 1, 2, 1], np.uint32)
            initial = rng.random(q.shape) * 0.25
            for gl in (False, True):
                X = kernels.likelihoodData(L) if gl else packGenotypes(x)
                h = pp @ qq.T

                # Keep constant-row references exact on double-only long double platforms
                h[:2] = pp[:2, :1]
                if gl:
                    h = np.clip(h, np.longdouble(1e-5), np.longdouble(1.0 - 1e-5))
                    l0, l1, l2 = L.astype(np.longdouble).transpose(2, 0, 1)
                    z = 1 - h
                    mass = np.stack((l0 * z**2, 2 * l1 * h * z, l2 * h**2))
                    post = mass / mass.sum(axis=0)
                    a, b = (post[1] + 2 * post[2]) / h, (2 * post[0] + post[1]) / z
                    keep = np.any(L != L[..., :1], axis=2)
                else:
                    a, b = x / h, (2 - x.astype(np.longdouble)) / (1 - h)
                    keep = x != 9
                for masked in (False, True):
                    Y = kernels.foldView(X, 1, 3, 491) if masked else X
                    obs = keep & ~foldMask((m, n), 1, 3, 491) if masked else keep
                    aa, bb = np.where(obs, a, 0), np.where(obs, b, 0)
                    pa, pb = aa @ qq, bb @ qq
                    den = pp * pa + (1 - pp) * pb
                    ref = np.divide(pp * pa, den, out=pp.copy(), where=den > 0)
                    ref = np.clip(ref, 1e-5, 1.0 - 1e-5)
                    for weighted in (False, True):
                        u, w = (ids, weights) if weighted else (np.arange(m), np.ones(m))
                        active = u[w > 0]
                        rp = pp.copy()
                        rp[active] = ref[active]
                        rt = initial + aa[u].T @ (w[:, None] * pp[u])
                        rt += bb[u].T @ (w[:, None] * (1 - pp[u]))
                        for fixed in (False, True):
                            state = sqp.emWorkspace(k, m, n, fixed)
                            if state is None:
                                continue
                            pool, work, _, qc = state
                            for sample in (False, True):
                                with self.subTest(
                                    K=k,
                                    gl=gl,
                                    masked=masked,
                                    weighted=weighted,
                                    fixed=fixed,
                                    sample=sample,
                                ):
                                    sums = np.empty((1, n) if sample else (len(work), n * (k + 1)))
                                    out, t = p.copy(), initial.copy()
                                    with pool.limit(limits=1, user_api="blas"):
                                        sqp.updateEm(
                                            None if gl else kernels.nativeData(Y),
                                            L if gl else None,
                                            p,
                                            None if fixed else out,
                                            q,
                                            t,
                                            work,
                                            sums,
                                            qc,
                                            ids if weighted else None,
                                            weights if weighted else None,
                                            *kernels._mask(Y),
                                            rows=None if gl else kernels.packedRows(Y),
                                        )
                                    np.testing.assert_allclose(
                                        out, pp if fixed else rp, atol=3e-12, rtol=3e-12
                                    )
                                    np.testing.assert_allclose(t, rt, atol=2e-9, rtol=3e-12)
                                    np.testing.assert_array_equal(t[3], initial[3])
            np.testing.assert_array_equal(p, pp.astype(float))
            np.testing.assert_array_equal(q, qq.astype(float))

    def test_packed_bytes_and_shifted_sample_spans_match_posteriors(self):
        m, k = 257, 5
        rng = np.random.default_rng(417)
        for n in (9, 11, 13, 15, 257, 259, 261, 263):
            nb = (n + 3) // 4
            raw = np.empty(m * nb + 1, np.uint8)
            b = raw[1:].reshape(m, nb)
            b[:] = (np.arange(m)[:, None] + 17 * np.arange(nb)) % 256
            b[-1] = 0x55
            code = ((b[:, :, None] >> (2 * np.arange(4))) & 3).reshape(m, -1)[:, :n]
            x = np.array([2, 9, 1, 0])[code]
            p = rng.uniform(0.1, 0.9, (m, k))
            p[0], p[1] = 1e-5, 1.0 - 1e-5
            q = rng.multinomial(128, np.full(k, 1 / k), n).astype(float) / 128
            pp, qq = p.astype(np.longdouble), q.astype(np.longdouble)
            h = pp @ qq.T

            # Keep constant rows exact when long double has float64 precision
            h[:2] = pp[:2, :1]
            a = np.where(x != 9, x / h, 0)
            c = np.where(x != 9, (2 - x) / (1 - h), 0)
            pa, pb = a @ qq, c @ qq
            den = pp * pa + (1 - pp) * pb
            rp = np.divide(pp * pa, den, out=pp.copy(), where=den > 0)
            rp = np.clip(rp, 1e-5, 1.0 - 1e-5)
            initial = rng.random(q.shape)
            rt = initial + a.T @ pp + c.T @ (1 - pp)
            b.flags.writeable = p.flags.writeable = q.flags.writeable = False
            for fixed in (False, True):
                state = sqp.emWorkspace(k, m, n, fixed)
                if state is None:
                    return
                pool, work, sums, qc = state
                for sample in (False, True):
                    with self.subTest(N=n, fixed=fixed, sample=sample):
                        out, t = p.copy(), initial.copy()
                        bias = np.empty((1, n)) if sample else sums
                        with pool.limit(limits=1, user_api="blas"):
                            sqp.updateEm(b, None, p, None if fixed else out, q, t, work, bias, qc)
                        np.testing.assert_allclose(out, pp if fixed else rp, atol=3e-12, rtol=3e-12)
                        np.testing.assert_allclose(t, rt, atol=2e-9, rtol=3e-12)
            np.testing.assert_array_equal(p, pp.astype(float))
            np.testing.assert_array_equal(q, qq.astype(float))

    def test_partitioned_maps_reuse_scratch_with_both_tile_tails(self):
        G, p, q, rng = makeEmFixture("packed", 259, 263, 9)
        parts = plink.packedFiles((G["data"][:73], G["data"][73:128], G["data"][128:]))
        X = {**G, "data": parts}
        X = kernels.foldView(X, 1, 3, 71)
        initial = rng.random(q.shape)
        rp, rt = p.copy(), initial.copy()
        kernels.accelP(X, p, rp, q, rt)
        state = sqp.emWorkspace(9, len(p), len(q))
        if state is None:
            return
        pool, work, sums, qc = state
        for _ in range(3):
            out, t = p.copy(), initial.copy()
            with pool.limit(limits=1, user_api="blas"):
                sqp.updateEm(
                    None,
                    None,
                    p,
                    out,
                    q,
                    t,
                    work,
                    sums,
                    qc,
                    fold=1,
                    folds=3,
                    seed=71,
                    rows=kernels.packedRows(X),
                )
            np.testing.assert_allclose(out, rp, atol=3e-12, rtol=3e-12)
            np.testing.assert_allclose(t, rt, atol=2e-9, rtol=3e-12)

    def test_workspace_is_bounded_and_falls_back_when_it_cannot_fit(self):
        for m, n, k in ((65_536, 2504, 5), (8192, 126_000, 32), (50_000, 400_000, 128)):
            for fixed in (False, True):
                with self.subTest(M=m, N=n, K=k, fixed=fixed):
                    state = sqp.emWorkspace(k, m, n, fixed)
                    if state is not None:
                        self.assertLessEqual(sum(a.nbytes for a in state[1:]), 64 << 20)
                    self.assertIsNone(sqp.emWorkspace(k, m, n, fixed, limit=1024))
        with self.assertRaises(ValueError):
            sqp.emWorkspace(129, 1, 1)

    def test_dispatch_covers_joint_fixed_and_weighted_updates(self):
        G, p, q, rng = makeEmFixture("packed", 1025, 1027, 9)
        ids = np.arange(len(p), dtype=np.uint32)
        weights = rng.integers(0, 4, len(p), dtype=np.uint32)
        for fn in ("accelP", "batchW", "stepQ", "stepBatchW"):
            initial = rng.random(q.shape)
            values = []
            for blas in (False, True):
                out, t = p.copy(), initial.copy()
                args = [p, q, t] if fn.startswith("step") else [p, out, q, t]
                if fn.endswith("W"):
                    args.extend((ids, weights))
                if blas:
                    getattr(kernels, fn)(G, *args)
                else:
                    with patch.object(kernels, "_blasEM", return_value=False):
                        getattr(kernels, fn)(G, *args)
                values.append((out, t))
            np.testing.assert_allclose(values[0][0], values[1][0], atol=3e-12, rtol=3e-12)
            np.testing.assert_allclose(values[0][1], values[1][1], atol=2e-9, rtol=3e-12)
        with patch.object(sqp, "emWorkspace", return_value=None):
            self.assertFalse(kernels._blasEM(G, p, p.copy(), q, np.zeros_like(q)))
        with patch.object(defaults, "SQP_BLAS_WORKSPACE_BYTES", 1024):
            self.assertFalse(kernels._blasEM(G, p, p.copy(), q, np.zeros_like(q)))
        with patch.object(sqp, "emWorkspace", side_effect=AssertionError("Small-K path")):
            self.assertFalse(kernels._blasEM(G, p[:, :3], None, q[:, :3], q.copy()))
