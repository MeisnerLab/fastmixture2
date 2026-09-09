"""Deterministic input fixtures and shared numerical checks."""

__author__ = "Jonas Meisner"

import unittest

import numpy as np

from fastmixture2 import gpu, kernels, shared
from fastmixture2.kernels import isFoldMasked, packedGenotypes


### Build one deterministic optimizer fixture
def makeFixture():
    rng = np.random.default_rng(19)
    M, N, K = 240, 40, 3
    p_true = rng.uniform(0.1, 0.9, (M, K))
    q_true = rng.dirichlet(np.ones(K), N)
    G = rng.binomial(2, p_true @ q_true.T).astype(np.uint8)
    P = rng.uniform(0.2, 0.8, (M, K))
    Q = rng.dirichlet(np.ones(K), N)
    block = np.arange(0, M, 2, dtype=np.uint32)
    return M, N, K, G, P, Q, block


### Encode one decoded test matrix with PLINK BED codes
def packGenotypes(G):
    M, N = G.shape
    code = np.ones((M, (N + 3) // 4, 4), dtype=np.uint8)
    recode = np.zeros(10, dtype=np.uint8)
    recode[[0, 1, 2, 9]] = (3, 2, 0, 1)
    code.reshape(M, -1)[:, :N] = recode[G]
    B = code[:, :, 0] | code[:, :, 1] << 2 | code[:, :, 2] << 4 | code[:, :, 3] << 6
    return packedGenotypes(B, N)


### Write one packed test matrix as a PLINK trio
def writePlink(pfx, G, fam=None, bim=None):
    M, N = G.shape
    if fam is None:
        fam = "".join(f"F{i} I{i} 0 0 0 -9\n" for i in range(N))
    if bim is None:
        bim = "".join(f"1 rs{i} 0 {i + 1} A C\n" for i in range(M))
    pfx.with_suffix(".fam").write_text(fam)
    pfx.with_suffix(".bim").write_text(bim)
    pfx.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01" + packGenotypes(G)["data"].tobytes())


### Decode one packed test fixture and apply its lazy fold mask
def _unpack(G):
    X = np.empty(kernels.genotypeShape(G), dtype=np.uint8)
    q_nrm = np.zeros(X.shape[1])
    shared.expandPacked(G["data"], X, q_nrm)
    if isFoldMasked(G):
        shared.maskFold(X, G["fold"], G["folds"], G["fold_seed"])
    return X


### Check P bounds and Q simplex constraints
def assertValid(p, q):
    assert np.all(np.isfinite(p))
    assert np.all(np.isfinite(q))
    assert np.all((p >= 1e-5) & (p <= 1.0 - 1e-5))
    np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-12)


### Form one direct reference EM map
def referenceEmMap(geno, p, q):
    h = p @ q.T
    observed = geno.astype(np.float64)
    dosage = np.where(geno == 9, 2.0 * h, observed)
    first = dosage / h
    second = (2.0 - dosage) / (1.0 - h)
    p_first = first @ q
    p_second = second @ q
    p_next = p * p_first / (p * (p_first - p_second) + p_second)
    p_next = np.clip(p_next, 1e-5, 1.0 - 1e-5)
    q_workspace = (first - second).T @ p + second.sum(axis=0)[:, None]
    q_next = np.clip(q * q_workspace / (2.0 * p.shape[0]), 1e-5, 1.0 - 1e-5)
    q_next /= q_next.sum(axis=1, keepdims=True)
    return p_next, q_next


### Load CUDA for device tests or report a missing device
def loadCupy():
    try:
        return gpu._loadCupy()
    except ValueError as err:
        raise unittest.SkipTest(str(err)) from err
