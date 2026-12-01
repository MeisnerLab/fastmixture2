"""Regression tests for loaded runtimes and nested BLAS thread limits."""

__author__ = "Jonas Meisner"

import os
import subprocess
import sys
import unittest

from fastmixture2.main import THREAD_ENV


### Isolate native runtime settings from the rest of the suite
class ThreadsTest(unittest.TestCase):
    def runCode(self, code, nested=None, limit=None):
        env = os.environ.copy()
        for key in THREAD_ENV:
            env[key] = "8"
        env["OMP_MAX_ACTIVE_LEVELS"] = "4"
        env["OMP_DYNAMIC"] = "TRUE"
        env.pop("OMP_NESTED", None)
        env["OMP_THREAD_LIMIT"] = str(8 if limit is None else limit)
        if nested is not None:
            # Import-order checks initialize OpenMP after setThreads
            env.pop("LD_PRELOAD", None)
            env["OMP_NESTED"] = nested
        res = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertNotIn("OMP: Info #268", res.stderr)

    def test_packed_svd_reduces_only_the_actual_worker_team(self):
        self.runCode(
            """
import numpy as np
from fastmixture2 import shared, svd

shared.setThreads(4)
m, n, k = 257, 1031, 3
b = np.arange(m * ((n + 3) // 4), dtype=np.uint32).astype(np.uint8).reshape(m, -1)
f = np.full(m, 0.25, np.float32)
x = np.empty((m, n), np.float32)
svd.plinkChunkPacked(b, x, f, n, 0)
a = np.random.default_rng(8754).standard_normal((m, k), dtype=np.float32)
h = np.empty((n, k), np.float32)
work = svd.packedWorkspace(m, n, k, False, 1 << 30, 64 << 20, True)
assert work is not None and work.shape[0] in (1, 4)
work.fill(np.nan)
svd.packedProducts(b, f, a, np.empty_like(h), h, work, 0)
np.testing.assert_allclose(h, x.astype(float).T @ a.astype(float), atol=3e-5, rtol=3e-6)
assert np.isnan(work[1:]).all()
""",
            limit=1,
        )

    def test_als_kernels_reduce_only_the_actual_worker_team(self):
        self.runCode(
            """
import numpy as np
from fastmixture2 import shared, svd, utils

shared.setThreads(4)
rng = np.random.default_rng(8755)
x = rng.normal(size=(1029, 7)).astype(np.float32)
w = rng.normal(size=(517, 7)).astype(np.float32)
p = rng.uniform(0.05, 0.95, x.shape).astype(np.float32)
aa, ab = svd.alsGram(p, x)
np.testing.assert_allclose(aa, p.astype(float).T @ p.astype(float), atol=1e-11, rtol=1e-12)
np.testing.assert_allclose(ab, p.astype(float).T @ x.astype(float), atol=1e-11, rtol=1e-12)
c = np.ascontiguousarray(np.linalg.solve(aa, ab).T, dtype=np.float64)
q = np.empty_like(w)
prev = rng.dirichlet(np.ones(7), w.shape[0]).astype(np.float32)
qa, qb, rmse = svd.alsUpdate(w, c, q, prev, True, True)
ref = (w.astype(float) @ c.T).astype(np.float32)
svd.projectQ(ref)
np.testing.assert_allclose(q, ref, atol=2e-6, rtol=0)
np.testing.assert_allclose(qa, q.astype(float).T @ q.astype(float), atol=1e-11, rtol=1e-12)
np.testing.assert_allclose(qb, q.astype(float).T @ w.astype(float), atol=1e-11, rtol=1e-12)
np.testing.assert_allclose(rmse, svd.rmseQ(q, prev), atol=1e-6, rtol=1e-6)
out_p, out_q = utils._factorALS(x, w, 4, 0.0, np.random.default_rng(19))
assert np.isfinite(out_p).all() and np.isfinite(out_q).all()
""",
            limit=1,
        )

    def test_deprecated_nesting_setting_is_removed_before_native_imports(self):
        code = """
import ctypes
import os
from fastmixture2.main import setThreads

setThreads(2)
assert 'OMP_NESTED' not in os.environ
assert os.environ['OMP_MAX_ACTIVE_LEVELS'] == '1'
from fastmixture2 import shared
from threadpoolctl import threadpool_info

libs = [p for p in threadpool_info() if p['user_api'] == 'openmp']
assert libs
for p in libs:
    lib = ctypes.CDLL(p['filepath'])
    assert lib.omp_get_max_active_levels() == 1
    assert lib.omp_get_max_threads() == 2
"""
        for nested in ("TRUE", "FALSE"):
            with self.subTest(nested=nested):
                self.runCode(code, nested)

    def test_limits_update_after_numerical_imports(self):
        self.runCode("""
import ctypes
import numpy as np
from scipy.linalg import cython_blas
from threadpoolctl import threadpool_info
from fastmixture2 import shared, sqp
from fastmixture2.main import setThreads

np.linalg.svd(np.eye(8))
for n in (1, 2, 1):
    setThreads(n)
    info = threadpool_info()
    assert info and all(p['num_threads'] <= n for p in info), info
    for p in info:
        if p['user_api'] == 'openmp':
            lib = ctypes.CDLL(p['filepath'])
            assert lib.omp_get_dynamic() == 0
            assert lib.omp_get_max_active_levels() == 1
    _, work = sqp.blasWorkspace(8, 513, 513)
    assert work.shape[0] <= n, work.shape
""")

    def test_limits_preserve_inherited_caps_after_first_import(self):
        code = """
import ctypes
import os
from fastmixture2.main import setThreads

limit = int(os.environ['OMP_THREAD_LIMIT'])
setThreads(1)
assert int(os.environ['OMP_THREAD_LIMIT']) == limit
from fastmixture2 import shared
from threadpoolctl import threadpool_info

for n in (1, 2, 1):
    setThreads(n)
    assert int(os.environ['OMP_THREAD_LIMIT']) == limit
    libs = [p for p in threadpool_info() if p['user_api'] == 'openmp']
    assert libs
    for p in libs:
        lib = ctypes.CDLL(p['filepath'])
        assert lib.omp_get_max_threads() == n
        assert lib.omp_get_thread_limit() == limit
        assert lib.omp_get_dynamic() == 0
        assert lib.omp_get_max_active_levels() == 1
"""
        for limit in (1, 2):
            with self.subTest(limit=limit):
                self.runCode(code, limit=limit)

    def test_limits_update_after_native_imports(self):
        self.runCode("""
import sys
from fastmixture2 import em, sqp, svd
from fastmixture2.main import setThreads
from threadpoolctl import threadpool_info

assert any(p['num_threads'] > 1 for p in threadpool_info())
assert 'numpy' not in sys.modules
setThreads(1)
info = threadpool_info()
assert info and all(p['num_threads'] <= 1 for p in info), info
_, work = sqp.blasWorkspace(8, 513, 513)
assert work.shape[0] == 1, work.shape
""")

    def test_tiled_blas_calls_use_the_requested_team(self):
        self.runCode("""
import ctypes as ct
import sys
import numpy as np
from scipy.linalg import cython_blas
from threadpoolctl import threadpool_info
from fastmixture2 import functions, kernels, sqp
from fastmixture2.main import setThreads

cap = cython_blas.__pyx_capi__['dgemm']
get_name, get_ptr = ct.pythonapi.PyCapsule_GetName, ct.pythonapi.PyCapsule_GetPointer
get_name.argtypes, get_name.restype = [ct.py_object], ct.c_char_p
get_ptr.argtypes, get_ptr.restype = [ct.py_object, ct.c_char_p], ct.c_void_p
name = get_name(cap)
sig = ct.CFUNCTYPE(None, *([ct.c_void_p] * 13))
gemm = sig(get_ptr(cap, name))
libs = [ct.CDLL(p['filepath']) for p in threadpool_info() if p['user_api'] == 'openmp']
apple = None
if sys.platform == 'darwin':
    lib = ct.CDLL('/System/Library/Frameworks/Accelerate.framework/Accelerate')
    if hasattr(lib, 'BLASGetThreading'):
        apple = lib
seen = []
ob = []

def scan(*args):
    seen.append((max(lib.omp_get_num_threads() for lib in libs),
                 None if apple is None else apple.BLASGetThreading(),
                 [(p.num_threads, p.dynlib.omp_get_num_threads(),
                   p.dynlib.omp_get_active_level(), p.dynlib.omp_get_max_active_levels())
                  for p in ob]))
    gemm(*args)

scan = sig(scan)

new_cap = ct.pythonapi.PyCapsule_New
new_cap.argtypes, new_cap.restype = [ct.c_void_p, ct.c_char_p, ct.c_void_p], ct.py_object
cython_blas.__pyx_capi__['dgemm'] = new_cap(ct.cast(scan, ct.c_void_p), name, None)
rng = np.random.default_rng(19)
B = rng.integers(0, 256, (259, (269 + 3) // 4), dtype=np.uint8)
G = kernels.packedGenotypes(B, 269)
K = 16
P = rng.uniform(0.1, 0.9, (259, K))
Q = rng.dirichlet(np.ones(K), 269)
V = functions.simplexBasis(K)
L = np.empty((0, 0, 3), np.float32)
setThreads(2)
state = sqp.emWorkspace(K, len(P), len(Q))
for n in (1, 2):
    setThreads(n)
    pool, work = sqp.blasWorkspace(K, 259, 269)
    blas = [p for p in pool.lib_controllers if p.user_api == 'blas']
    ob = [p for p in blas if p.internal_api == 'openblas' and p.threading_layer == 'openmp']
    for q_side in (True, False):
        X = Q if q_side else P
        out, H, grad = np.empty_like(X), np.empty((len(X), K, K)), np.empty_like(X)
        seen.clear()
        old = None
        if apple is not None:
            apple.BLASSetThreading(0)
            old = apple.BLASGetThreading()
        with pool.limit(limits=1, user_api='blas'):
            # A shared OpenMP runtime reports the outer team capacity
            assert all(p.num_threads == 1 or
                       (p in ob and p.num_threads == n) for p in blas)
            sqp.updateBlas(G['data'], L, P, Q, out, H, grad, V, work,
                           q_side, False, len(Q))
        assert seen and all(1 <= t <= n for t, _, _ in seen), seen
        expected = 1 if sys.platform == 'darwin' and apple is None else n
        assert max(t for t, _, _ in seen) == expected, seen
        for _, _, info in seen:
            for cap, team, level, limit in info:
                assert limit == 1 and (cap == 1 or (team == n and level == 1)), info
        assert apple is None or all(mode == 1 for _, mode, _ in seen), seen
        assert apple is None or apple.BLASGetThreading() == old
        assert np.isfinite(out).all()
    if state is not None:
        pool, work, sums, qc = state
        seen.clear()
        old = None if apple is None else apple.BLASGetThreading()
        out, t = np.empty_like(P), np.zeros_like(Q)
        with pool.limit(limits=1, user_api='blas'):
            sqp.updateEm(G['data'], None, P, out, Q, t, work, sums, qc)
        assert seen and all(1 <= size <= n for size, _, _ in seen), seen
        assert max(size for size, _, _ in seen) == n, seen
        assert apple is None or all(mode == 1 for _, mode, _ in seen), seen
        assert apple is None or apple.BLASGetThreading() == old
        assert np.isfinite(out).all() and np.isfinite(t).all()
""")

    def test_em_reduction_ignores_workers_removed_by_openmp_limits(self):
        self.runCode(
            """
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
""",
            limit=1,
        )


if __name__ == "__main__":
    unittest.main()
