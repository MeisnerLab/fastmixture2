"""Check exact, bounded matrix formatting."""

__author__ = "Jonas Meisner"

import unittest
from unittest.mock import patch

import numpy as np

from fastmixture2 import defaults, shared, utils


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

    def test_fixed_text_preserves_double_payloads_and_row_order(self):
        rng = np.random.default_rng(1409)
        bits = rng.integers(0, 0x3FF0000000000001, (1537, 7), dtype=np.uint64)
        x = bits.view(np.float64)
        x[::3] = rng.uniform(0, 1, x[::3].shape)
        self.checkText(x)

    def test_fixed_text_falls_back_without_changing_general_output(self):
        x = np.array([[0.0, -0.0, -1.0], [np.inf, -np.inf, np.nan], [1.1, 1e200, 1e-300]])
        self.assertIsNone(shared.fixedText(x))
        with patch.object(shared, "fixedText", wraps=shared.fixedText) as call:
            fmt = "%.10f %.10f %.10f\n"
            self.assertEqual("".join(utils._matrixText(x, " ", 2)), (fmt * 3) % tuple(x.flat))
            self.assertEqual(call.call_count, 2 if shared.FIXED_TEXT else 0)
        with np.errstate(over="ignore"):
            small = x.astype(np.float32)
        for x in (small, x[:, ::-1]):
            with self.subTest(dtype=x.dtype, strides=x.strides):
                self.assertEqual("".join(utils._matrixText(x, " ", 2)), (fmt * 3) % tuple(x.flat))
        x = np.array([[0.2, 0.8]])
        with patch.object(defaults, "OUTPUT_FORMAT", "%.3e"):
            self.assertEqual("".join(utils._matrixText(x, " ", 2)), "2.000e-01 8.000e-01\n")

    def test_fixed_text_keeps_batches_bounded(self):
        x = np.full((65_536, 7), 0.25)
        parts = list(utils._matrixText(x, " ", 65_536))
        self.assertEqual(sum(t.count("\n") for t in parts), len(x))
        self.assertLessEqual(max(map(len, parts)), 4 << 20)
        self.assertIsNone(shared.fixedText(np.empty((0, 7))))
        self.assertIsNone(shared.fixedText(np.empty((3, 0))))
