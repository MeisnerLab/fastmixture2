"""Regression tests for frequency cache."""

__author__ = "Jonas Meisner"

import gzip
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import writePlink

from fastmixture2 import defaults, functions, kernels, shared, utils
from fastmixture2 import fastmixture2 as app
from fastmixture2.main import buildParser


### Write a small likelihood panel with a fixed seed
def writeBeagle(path, seed=914):
    rng = np.random.default_rng(seed)
    L = rng.dirichlet([0.4, 0.4, 0.4], (31, 11))
    with gzip.open(path, "wt") as out:
        out.write("marker allele1 allele2 " + " ".join(f"s{i} s{i} s{i}" for i in range(11)) + "\n")
        for j, row in enumerate(L):
            out.write(f"m{j} A C " + " ".join(map(str, row.ravel())) + "\n")


### Build a likelihood cache with pooled marker frequencies
def makeCachedFixture(tmp_path):
    source, cache = tmp_path / "source.beagle.gz", tmp_path / "panel.gl.npy"
    writeBeagle(source)
    G, _, M, _, _ = utils.readBeagle(source, cache)
    f = np.empty(M, dtype=np.float32)
    kernels.estimateFreq(G, f, empty=-1.0)
    utils._saveFrequencyCache(G, f)
    return source, cache, G, f


### Check frequency cache
class FrequencyCacheTest(unittest.TestCase):
    def test_cli_keeps_cached_frequencies_until_restarts_finish(self):
        for gl in (False, True):
            with self.subTest(gl=gl), tempfile.TemporaryDirectory() as dr:
                root = Path(dr)
                if gl:
                    source, cache, G, cached = makeCachedFixture(root)
                    opts = ["--beagle", str(source), "--gl-cache", str(cache)]
                else:
                    rng = np.random.default_rng(916)
                    raw = rng.integers(0, 3, (31, 11), dtype=np.uint8)
                    raw[0] = 9
                    source = root / "panel"
                    writePlink(source, raw)
                    G, _, _, _ = utils.readPlink(source)
                    cached = G["freq"]
                    opts = ["--bfile", str(source)]
                ref = np.empty(G["data"].shape[0], dtype=np.float32)
                kernels.estimateFreq(
                    {key: value for key, value in G.items() if key != "freq"}, ref, empty=-1.0
                )
                np.testing.assert_array_equal(cached, ref)
                for n in (0, 1):
                    seen = []

                    def fit(X, *_args, **_kw):
                        self.assertEqual("freq" in X, bool(n))
                        seen.append(X)
                        return {"like": -1.0, "iter": 1, "conv": True, "status": "converged"}

                    def restart(X, _P, _Q, _nrm, _rng, _run, res, count):
                        self.assertEqual(count, 1)
                        self.assertIs(X, seen[0])
                        self.assertIn("freq", X)
                        f = np.empty_like(ref)
                        kernels.estimateFreq(X, f, empty=-1.0)
                        np.testing.assert_array_equal(f, ref)
                        return res

                    args = opts + [
                        "--K",
                        "3",
                        "--random-init",
                        "--threads",
                        "1",
                        "--iter",
                        "1",
                        "--restarts",
                        str(n),
                        "--out",
                        str(root / f"fit{n}"),
                    ]
                    with (
                        self.subTest(restarts=n),
                        patch.object(functions, "hybridRun", side_effect=fit),
                        patch.object(functions, "restartRun", side_effect=restart) as repeat,
                        patch.object(
                            shared,
                            "estimateFreqPacked",
                            side_effect=AssertionError("BED rescanned"),
                        ),
                        patch.object(
                            shared,
                            "estimateLikelihoodFreq",
                            side_effect=AssertionError("GL rescanned"),
                        ),
                        redirect_stdout(StringIO()),
                    ):
                        app.main(buildParser().parse_args(args))
                    self.assertEqual(repeat.call_count, n)
                    self.assertEqual(len(seen), 1)
                    self.assertNotIn("freq", seen[0])

    def test_metadata_keeps_its_generation_when_cache_is_replaced(self):
        with tempfile.TemporaryDirectory() as dr:
            root = Path(dr)
            source, cache, G, _ = makeCachedFixture(root)
            saved = json.loads(Path(f"{cache}.json").read_text())
            replacement = root / "replacement.npy"
            np.save(replacement, G["data"][..., ::-1])
            os.replace(replacement, cache)
            utils._writeLikelihoodMeta(cache, saved)
            self.assertIsNone(utils._openLikelihoodCache(cache, utils._beagleKey(source)))

    def test_cached_initialization_reuses_exact_frequencies_without_native_scan(self):
        with (
            tempfile.TemporaryDirectory() as dr,
            patch.object(defaults, "INITIALIZATION_MARKERS", 19),
            patch.object(defaults, "SVD_POWER_ITERATIONS", 1),
        ):
            tmp_path = Path(dr)
            source, cache = tmp_path / "source.beagle.gz", tmp_path / "panel.gl.npy"
            writeBeagle(source)
            G, _, _, _, _ = utils.readBeagle(source, cache)
            f = np.empty(G["data"].shape[0], dtype=np.float32)
            kernels.estimateFreq(G, f, empty=-1.0)
            raw_key = utils._likelihoodCacheKey(cache)
            p0, q0 = utils.initializeUnsupervised(G, 3, np.random.default_rng(17), strict=False)
            self.assertEqual(utils._likelihoodCacheKey(cache), raw_key)
            with patch.object(
                utils.gzip, "open", side_effect=AssertionError("source decompressed")
            ):
                loaded, _, _, _, reused = utils.readBeagle(source, cache)
            self.assertTrue(reused and "freq" in loaded)
            np.testing.assert_array_equal(loaded["freq"], f)
            with patch.object(
                shared, "estimateLikelihoodFreq", side_effect=AssertionError("GL rescanned")
            ):
                p1, q1 = utils.initializeUnsupervised(
                    loaded, 3, np.random.default_rng(17), strict=False
                )
            np.testing.assert_allclose(p0, p1, atol=1e-12, rtol=0)
            np.testing.assert_allclose(q0, q1, atol=1e-12, rtol=0)

    def test_frequency_cache_preserves_empty_sentinel_and_cv_uses_training_only(self):
        with tempfile.TemporaryDirectory() as dr:
            tmp_path = Path(dr)
            source, cache, G, f = makeCachedFixture(tmp_path)
            G, _, _, _, _ = utils.readBeagle(source, cache)
            G["freq"] = np.full_like(f, -1.0)
            out = np.empty_like(f)
            kernels.estimateFreq(G, out)
            np.testing.assert_array_equal(out, 0.5)
            kernels.estimateFreq(G, out, empty=-1.0)
            np.testing.assert_array_equal(out, -1.0)
            X = kernels.foldView(G, 1, 3, 1881)
            expected = np.empty_like(f)
            shared.estimateLikelihoodFreq(G["data"], expected, 1, 3, 1881, -1.0)
            kernels.estimateFreq(X, out, empty=-1.0)
            np.testing.assert_array_equal(out, expected)
            before = (tmp_path / "panel.gl.npy.freq.npy").read_bytes()
            utils._saveFrequencyCache(X, out)
            self.assertEqual((tmp_path / "panel.gl.npy.freq.npy").read_bytes(), before)

    def test_replaced_generation_rejects_stale_frequency_writes(self):
        for replacement in ("source", "raw_cache"):
            with self.subTest(replacement=replacement):
                with tempfile.TemporaryDirectory() as dr:
                    tmp_path = Path(dr)
                    source, cache, old, f = makeCachedFixture(tmp_path)
                    if replacement == "source":
                        writeBeagle(source, seed=915)
                    else:
                        fresh = tmp_path / "replacement.npy"
                        np.save(fresh, old["data"])
                        os.replace(fresh, cache)
                    new, _, _, _, reused = utils.readBeagle(source, cache)
                    self.assertTrue(not reused and "freq" not in new)
                    utils._saveFrequencyCache(old, f)
                    self.assertNotIn(
                        "frequencies", json.loads((tmp_path / "panel.gl.npy.json").read_text())
                    )
                    actual = np.empty_like(f)
                    kernels.estimateFreq(new, actual, empty=-1.0)
                    utils._saveFrequencyCache(new, actual)
                    loaded, _, _, _, reused = utils.readBeagle(source, cache)
                    self.assertTrue(reused)
                    np.testing.assert_array_equal(loaded["freq"], actual)

    def test_invalid_frequency_sidecar_does_not_rebuild_valid_raw_cache(self):
        for corruption in (
            "missing",
            "replaced",
            "version",
            "shape",
            "dtype",
            "nan",
            "range",
            "truncated",
        ):
            with self.subTest(corruption=corruption):
                with tempfile.TemporaryDirectory() as dr:
                    tmp_path = Path(dr)
                    source, cache, _, f = makeCachedFixture(tmp_path)
                    sidecar = tmp_path / "panel.gl.npy.freq.npy"
                    meta = tmp_path / "panel.gl.npy.json"
                    saved = json.loads(meta.read_text())
                    if corruption == "missing":
                        sidecar.unlink()
                    elif corruption == "version":
                        saved["frequencies"]["version"] = defaults.LIKELIHOOD_FREQUENCY_VERSION + 1
                    else:
                        bad = f.copy()
                        if corruption == "shape":
                            bad = bad[:-1]
                        elif corruption == "dtype":
                            bad = bad.astype(np.float64)
                        elif corruption == "nan":
                            bad[0] = np.nan
                        elif corruption == "range":
                            bad[0] = 1.1
                        np.save(sidecar, bad)
                        if corruption == "truncated":
                            sidecar.write_bytes(b"incomplete")
                        if corruption != "replaced":
                            saved["frequencies"].update(utils._likelihoodCacheKey(sidecar))
                    meta.write_text(json.dumps(saved))
                    with patch.object(
                        utils.gzip, "open", side_effect=AssertionError("raw cache rebuilt")
                    ):
                        G, _, _, _, reused = utils.readBeagle(source, cache)
                    self.assertTrue(reused and "freq" not in G)
                    actual = np.empty_like(f)
                    kernels.estimateFreq(G, actual, empty=-1.0)
                    np.testing.assert_array_equal(actual, f)
                    utils._saveFrequencyCache(G, actual)
                    loaded, _, _, _, _ = utils.readBeagle(source, cache)
                    np.testing.assert_array_equal(loaded["freq"], f)

    def test_frequency_write_failure_is_optional_and_uncached_reads_create_no_files(self):
        with tempfile.TemporaryDirectory() as dr, patch.object(defaults, "SVD_POWER_ITERATIONS", 0):
            tmp_path = Path(dr)
            source = tmp_path / "source.beagle.gz"
            writeBeagle(source)
            G, _, _, _, _ = utils.readBeagle(source)
            utils.initializeUnsupervised(G, 3, np.random.default_rng(17), strict=False)
            self.assertEqual(list(tmp_path.iterdir()), [source])
            cache = tmp_path / "panel.gl.npy"
            G, _, _, _, _ = utils.readBeagle(source, cache)
            with patch.object(utils.os, "replace", side_effect=OSError("read-only cache")):
                p, q = utils.initializeUnsupervised(G, 3, np.random.default_rng(17), strict=False)
            self.assertTrue(np.all(np.isfinite(p)) and np.all(np.isfinite(q)))
            self.assertFalse(list(tmp_path.glob(".fastmixture2-freq-*")))
            loaded, _, _, _, reused = utils.readBeagle(source, cache)
            self.assertTrue(reused and "freq" not in loaded)

    def test_frequency_sidecar_cannot_alias_input(self):
        for alias in ("direct", "symlink", "hardlink"):
            with self.subTest(alias=alias):
                with tempfile.TemporaryDirectory() as dr:
                    tmp_path = Path(dr)
                    source = tmp_path / "source.beagle.gz"
                    writeBeagle(source)
                    cache = tmp_path / "panel.gl.npy"
                    sidecar = tmp_path / "panel.gl.npy.freq.npy"
                    if alias == "direct":
                        source.rename(sidecar)
                        source = sidecar
                    elif alias == "symlink":
                        sidecar.symlink_to(source)
                    else:
                        os.link(source, sidecar)
                    args = buildParser().parse_args(["--beagle", str(source), "-k", "3"])
                    with self.assertRaisesRegex(
                        ValueError, "Likelihood frequency cache path aliases Beagle input"
                    ):
                        app._validatePaths(
                            args, *(tmp_path / x for x in ("q", "p", "se", "log")), cache
                        )


if __name__ == "__main__":
    unittest.main()
