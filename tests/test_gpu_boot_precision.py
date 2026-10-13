"""Check shared CUDA GL weights and weighted EM rescue at probability bounds."""

__author__ = "Jonas Meisner"

import unittest

import numpy as np
from helpers import assertValid, loadCupy

from fastmixture2 import gpu, kernels

_PROBE = r"""
// Compare bootstrap and regular EM weights at the same probability.
extern "C" __global__ void boot_precision(
        const float *L, const double *h, double *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double p[FM_K], q[FM_K] = {};
    for (int k = 0; k < FM_K; ++k) p[k] = h[i];
    q[0] = 1.0;
    double a, b, c, d;
    boot_ratios(L, i, 0, 1, 0, h[i], a, b);
    gl_weights(L + 3 * i, p, q, c, d);
    out[4 * i] = a;
    out[4 * i + 1] = b;
    out[4 * i + 2] = c;
    out[4 * i + 3] = d;
}
"""


### Derive posterior weights without subtracting dosage from two
def weights(L, h):
    x, u = L.astype(np.float64), 1.0 - h
    w0, w1, w2 = x[..., 0] * u * u, 2.0 * x[..., 1] * h * u, x[..., 2] * h * h
    den = w0 + w1 + w2
    a, b = (w1 + 2.0 * w2) / den / h, (2.0 * w0 + w1) / den / u
    flat = (x[..., 0] == x[..., 1]) & (x[..., 1] == x[..., 2])
    a[flat], b[flat] = 0.0, 0.0
    return a, b


### Check the actual shared helper and weighted bootstrap maps
class BootstrapPrecisionCudaTest(unittest.TestCase):
    def test_bootstrap_weights_share_the_stable_posterior_formula(self):
        cp = loadCupy()
        h = np.tile([1e-5, 0.3, 1.0 - 1e-5], 6)
        L = np.repeat(
            np.float32(
                [
                    [1, 0, 0],
                    [0, 1, 0],
                    [0, 0, 1],
                    [0.49, 0.02, 0.49],
                    [0.001, 0.099, 0.9],
                    [1 / 3] * 3,
                ]
            ),
            3,
            axis=0,
        )
        a, b = weights(L, h)
        src = gpu._CUDA_SOURCE + gpu._LIKELIHOOD_CUDA_SOURCE
        src += gpu._TILED_CUDA_SOURCE + gpu._BOOT_CUDA_SOURCE + _PROBE
        src = gpu._kernelSource(src, 3, gpu._kernelConfiguration(3)[0], True)
        mod = cp.RawModule(code=src, options=("--std=c++17",))
        fn = mod.get_function("boot_precision")
        out = cp.empty((h.size, 4), cp.float64)
        fn((1,), (128,), (cp.asarray(L), cp.asarray(h), out, np.int32(h.size)))
        got = out.get()
        np.testing.assert_array_equal(got[:, :2], got[:, 2:])
        np.testing.assert_allclose(got[:, 0], a, atol=2e-13, rtol=2e-14)
        np.testing.assert_allclose(got[:, 1], b, atol=2e-13, rtol=2e-14)
        del mod, fn, out
        gpu._releaseCuda(cp)

    def test_weighted_boundary_maps_and_em_rescue_preserve_modes(self):
        cp = loadCupy()
        rng = np.random.default_rng(947)
        M, N = 37, 43
        u = np.array([0, 1, 2, 3, 6, 12, 18, 25, 36], np.uint32)
        w = np.array([2, 5, 0, 4, 5, 6, 3, 8, 3], np.uint32)
        for K in (3, 17):
            P = rng.uniform(0.1, 0.9, (M, K))
            P[0], P[1] = 1e-5, 1.0 - 1e-5
            Q = rng.dirichlet(np.ones(K), N)
            Q[:K] = np.eye(K)
            L = rng.dirichlet([0.3, 0.2, 0.4], (M, N)).astype(np.float32)
            L[0], L[1] = [0.49, 0.02, 0.49], [0.9, 0.099, 0.001]
            L[3], L[:, -1] = np.float32(1.0 / 3.0), np.float32(1.0 / 3.0)
            L[u[4], :3] = [0.333, 0.334, 0.333]
            G = kernels.likelihoodData(L)
            for mode in ("joint", "fixed", "supervised"):
                fixed, y, q = mode == "fixed", None, Q.copy()
                if mode == "supervised":
                    y = np.zeros(N, np.uint8)
                    y[-3:] = [1, 2, 3]
                q_start = q.copy()
                for streamed in (False, True):
                    with self.subTest(K=K, mode=mode, streamed=streamed):
                        run = {"fixed": fixed}
                        if streamed:
                            run["boot_bytes"] = 5 * G["data"][0].nbytes
                        D = gpu._bootBackend(cp, np, G, P, q, y, run)
                        D["u"] = u
                        if "s" in D:
                            D["s"][: u.size].set(u)
                        D["w"][: u.size].set(w)
                        p = D["P"][: u.size]
                        p.set(P[u])
                        cp.copyto(D["Q"], D["Q0"])
                        gpu._superQ(D, D["Q"])
                        q0 = D["Q"].get()
                        if y is not None:
                            np.testing.assert_array_equal(D["Q0"].get()[y > 0], q0[y > 0])
                        h = np.clip(P[u] @ q0.T, 1e-5, 1.0 - 1e-5)
                        a, b = weights(L[u], h)
                        sa, sb = a @ q0, b @ q0
                        den = P[u] * sa + (1.0 - P[u]) * sb
                        pr = np.clip(
                            np.divide(P[u] * sa, den, out=P[u].copy(), where=den > 0),
                            1e-5,
                            1 - 1e-5,
                        )
                        pr[w == 0] = P[u[w == 0]]
                        t = (a - b).T @ (w[:, None] * P[u]) + (w[:, None] * b).sum(0)[:, None]
                        obs = np.any(L[u] != L[u, :, :1], axis=2)
                        n = 2.0 * (w[:, None] * obs).sum(axis=0)
                        keep = n > 0.0
                        qr = q0.copy()
                        qr[keep] = np.clip(q0[keep] * t[keep] / n[keep, None], 1e-5, 1.0 - 1e-5)
                        qr[keep] /= qr[keep].sum(axis=1, keepdims=True)
                        if y is not None:
                            qr[y > 0] = q0[y > 0]
                        po = None if fixed else D["P1"][: u.size]
                        gpu._bootScan(D, p, D["Q"], po, D["Q1"])
                        np.testing.assert_allclose(D["Q1"].get(), qr, atol=2e-10, rtol=2e-10)
                        if not fixed:
                            np.testing.assert_allclose(po.get(), pr, atol=2e-10, rtol=2e-10)
                        L0 = gpu._bootScan(D, p, D["Q"])
                        L1 = gpu._bootScan(D, p if fixed else po, D["Q1"])
                        p2 = None if fixed else D["P2"][: u.size]
                        gpu._bootScan(D, p if fixed else po, D["Q1"], p2, D["Q2"])
                        L2 = gpu._bootScan(D, p if fixed else p2, D["Q2"])
                        ll = gpu._bootEmStep(D, L0)
                        self.assertGreaterEqual(ll + 1e-9, max(L0, L1, L2))
                        self.assertAlmostEqual(ll, gpu._bootScan(D, p, D["Q"]), places=9)
                        assertValid(p.get(), D["Q"].get())
                        if fixed:
                            np.testing.assert_array_equal(p.get(), P[u])
                        if y is not None:
                            np.testing.assert_array_equal(D["Q"].get()[y > 0], q0[y > 0])
                        np.testing.assert_array_equal(q, q_start)
                        del D, p, po, p2
        gpu._releaseCuda(cp)


if __name__ == "__main__":
    unittest.main()
