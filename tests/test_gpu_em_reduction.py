"""Check exact CUDA EM reduction trees and reusable shared buffers."""

__author__ = "Jonas Meisner"

import unittest

import numpy as np
from helpers import loadCupy

from fastmixture2 import gpu

_PROBE = r"""
extern "C" __global__ void probe_boot_sum(
        const double *x, double *out, int count) {
    const int t = threadIdx.x;
    for (int i = 0; i < count; ++i) {
        const long long j = ((long long)blockIdx.x * count + i) * 128 + t;
        out[j] = boot_sum(x[j]);
    }
}

extern "C" __global__ void probe_gl_reduce(
        const double *x, double *out, int count) {
    extern __shared__ double shared[];
    double val[2 * FM_K];
    for (int k = 0; k < count; ++k)
        val[k] = x[((long long)blockIdx.x * count + k) * FM_BLOCK + threadIdx.x];
    gl_reduce(shared, val, count);
    if (threadIdx.x == 0)
        for (int k = 0; k < count; ++k) out[blockIdx.x * count + k] = shared[k * FM_BLOCK];
}
"""


### Compile the production helpers without unrelated kernels
def probes(cp, K, block):
    src = gpu._LIKELIHOOD_CUDA_SOURCE
    a = src.index("__device__ __forceinline__ void gl_reduce(")
    b = src.index('extern "C" __global__ void update_p_likelihood(', a)
    gl = src[a:b]
    src = gpu._BOOT_CUDA_SOURCE
    a, b = src.index("__device__ double boot_sum("), src.index("__device__ double boot_entry(")
    src = "#define FM_K %(components)d\n#define FM_BLOCK %(block_size)d\n" + gl + src[a:b] + _PROBE
    return cp.RawModule(code=gpu._kernelSource(src, K, block, True), options=("--std=c++17",))


### Reproduce the original binary tree with independent FP64 additions
def tree(x):
    x = x.copy()
    n = x.shape[-1] // 2
    while n:
        x[..., :n] += x[..., n : 2 * n]
        n //= 2
    return x[..., 0]


### Include cancellation, scale changes, signed zeros and tiny values
def values(n):
    rng = np.random.default_rng(979)
    x = rng.standard_normal((12, n))
    x[0], x[1], x[2] = 0.0, -0.0, 1.0
    x[3] = np.where(np.arange(n) % 2, -1.0, 1.0)
    x[4] = np.resize([2.0**53, 1.0, -(2.0**53), 1.0], n)
    x[5] = np.resize([2.0**900, 2.0**-900, -(2.0**900), -(2.0**-900)], n)
    x[6] = np.where(np.arange(n) < n // 2, 2.0**54, -(2.0**54))
    x[7] = rng.integers(-16, 17, n) * 2.0**-40
    x[8] *= np.exp2(rng.integers(-900, 901, n))
    x[9] = np.nextafter(1.0, 2.0)
    x[10] = np.where(np.arange(n) % 8 == 0, np.finfo(float).tiny, 0.0)
    x[11] = np.resize([1e-300, -1e-300, 1e-310, -1e-310], n)
    return x


class EmReductionCudaTest(unittest.TestCase):
    def test_boot_sum_matches_binary_tree_for_every_thread_and_repeated_calls(self):
        cp = loadCupy()
        v = values(128)
        x = np.stack([np.roll(v, 3 * i, axis=1) for i in range(5)])
        ref = np.broadcast_to(tree(x)[..., None], x.shape)
        out = cp.empty(x.shape, cp.float64)
        mod = probes(cp, 3, 128)
        mod.get_function("probe_boot_sum")((5,), (128,), (cp.asarray(x), out, np.int32(v.shape[0])))
        got = out.get()
        np.testing.assert_array_equal(got, ref)
        self.assertEqual(got.tobytes(), ref.tobytes())

    def test_gl_reduce_matches_binary_tree_at_each_supported_block_size(self):
        cp = loadCupy()
        for K in (1, 3, 8, 16):
            for block in (32, 64, 128):
                v, mod = values(block), probes(cp, K, block)
                fn = mod.get_function("probe_gl_reduce")
                for count in (K, 2 * K):
                    x = np.stack(
                        [
                            np.roll(v[(np.arange(count) + i) % len(v)], i, axis=1)
                            for i in range(len(v))
                        ]
                    )
                    ref, out = tree(x), cp.empty((len(v), count), cp.float64)
                    with self.subTest(K=K, block=block, count=count):
                        fn(
                            (len(v),),
                            (block,),
                            (cp.asarray(x), out, np.int32(count)),
                            shared_mem=count * block * 8,
                        )
                        got = out.get()
                        np.testing.assert_array_equal(got, ref)
                        self.assertEqual(got.tobytes(), ref.tobytes())


if __name__ == "__main__":
    unittest.main()
