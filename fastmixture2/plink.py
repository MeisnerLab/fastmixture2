"""Ordered PLINK inputs and bounded access to partitioned packed rows."""

__author__ = "Jonas Meisner"

import mmap
import os
from bisect import bisect_right
from itertools import accumulate


### Preserve explicit or shell-expanded PLINK prefix order
def prefixes(bfile):
    out = (bfile,) if isinstance(bfile, (str, bytes, os.PathLike)) else tuple(bfile)
    out = tuple(os.fsdecode(os.fspath(p)) for p in out)
    if not out or any(not p for p in out):
        raise ValueError("At least one nonempty PLINK prefix is required")
    if len({os.path.realpath(p) for p in out}) != len(out):
        raise ValueError("PLINK prefixes must be unique")
    return out


### Enumerate every input in physical marker order
def files(bfile):
    return tuple(f"{p}.{ext}" for p in prefixes(bfile) for ext in ("bed", "bim", "fam"))


### Describe one input or an ordered panel without expanding the log
def label(bfile):
    p = prefixes(bfile)
    return f"{p[0]}.bed" if len(p) == 1 else f"{p[0]}.bed ... {p[-1]}.bed ({len(p)} files)"


### Apply access hints only to readonly file-backed arrays
def mappedAdvice(X, np, name):
    a = getattr(mmap, name, None)
    if a is None:
        return
    for X in X.parts if isinstance(X, PackedFiles) else (X,):
        if X is None or X.flags.writeable:
            continue
        while X is not None and not isinstance(X, np.memmap):
            X = getattr(X, "base", None)
        if X is not None and X.mode == "r":
            try:
                X._mmap.madvise(a)
            except (AttributeError, OSError, ValueError):
                pass


### Retain mapped chromosomes and one native address per marker
class PackedFiles:
    def __init__(self, parts):
        import numpy as np

        self.parts = tuple(parts)
        if not self.parts or any(
            not isinstance(x, np.ndarray)
            or x.dtype != np.uint8
            or x.ndim != 2
            or not x.flags.c_contiguous
            or min(x.shape) == 0
            or x.shape[1] != self.parts[0].shape[1]
            for x in self.parts
        ):
            raise ValueError("Packed files require nonempty contiguous uint8 rows of equal width")
        self.offsets = (0, *accumulate(x.shape[0] for x in self.parts))
        self.shape = (self.offsets[-1], self.parts[0].shape[1])
        self.dtype = np.dtype(np.uint8)
        self.ndim = 2
        self.nbytes = self.shape[0] * self.shape[1]
        self.rows = np.empty(self.shape[0], dtype=np.uintp)
        for b, x in zip(self.offsets[:-1], self.parts, strict=True):
            for j in range(0, len(x), 4096):
                e = min(j + 4096, len(x))
                self.rows[b + j : b + e] = (
                    x.ctypes.data + np.arange(j, e, dtype=np.uintp) * x.shape[1]
                )
        self.rows.flags.writeable = False

    def __getitem__(self, key):
        import numpy as np

        if isinstance(key, (int, np.integer)):
            j = int(key)
            if j < 0:
                j += self.shape[0]
            if not 0 <= j < self.shape[0]:
                raise IndexError("Packed row index is outside the panel")
            k = bisect_right(self.offsets, j) - 1
            return self.parts[k][j - self.offsets[k]]
        if isinstance(key, slice):
            b, e, step = key.indices(self.shape[0])
            if step != 1:
                raise ValueError("Packed file slices must be consecutive")
            if e <= b:
                return np.empty((0, self.shape[1]), dtype=self.dtype)
            k = bisect_right(self.offsets, b) - 1
            if e <= self.offsets[k + 1]:
                return self.parts[k][b - self.offsets[k] : e - self.offsets[k]]
            return self.copyto(np.empty((e - b, self.shape[1]), dtype=self.dtype), b)
        return self.take(key)

    def copyto(self, out, b=0):
        import numpy as np

        if out.shape[1:] != self.shape[1:] or out.dtype != self.dtype:
            raise ValueError("Packed row output has incompatible dimensions or dtype")
        for j, x in self.blocks(b, b + out.shape[0]):
            np.copyto(out[j : j + len(x)], x)
        return out

    def blocks(self, b, e):
        if not 0 <= b <= e <= self.shape[0]:
            raise IndexError("Packed row range is outside the panel")
        j, k = b, bisect_right(self.offsets, b) - 1
        while j < e:
            end = min(e, self.offsets[k + 1])
            yield j - b, self.parts[k][j - self.offsets[k] : end - self.offsets[k]]
            j, k = end, k + 1

    def take(self, idx, out=None):
        import numpy as np

        idx = np.asarray(idx)
        if idx.ndim != 1 or idx.dtype.kind not in "iu":
            raise IndexError("Packed row indices must be a one-dimensional integer array")
        if np.any(idx >= self.shape[0]):
            raise IndexError("Packed row index is outside the panel")
        idx = idx.astype(np.int64, copy=True)
        idx[idx < 0] += self.shape[0]
        if np.any(idx < 0):
            raise IndexError("Packed row index is outside the panel")
        shape = (len(idx), self.shape[1])
        if out is None:
            out = np.empty(shape, dtype=self.dtype)
        elif out.shape != shape or out.dtype != self.dtype:
            raise ValueError("Packed row output has incompatible dimensions or dtype")
        if np.all(idx[1:] >= idx[:-1]):
            for k, x in enumerate(self.parts):
                b, e = np.searchsorted(idx, self.offsets[k : k + 2])
                if b < e:
                    np.take(x, idx[b:e] - self.offsets[k], axis=0, out=out[b:e], mode="clip")
            return out
        part = np.searchsorted(self.offsets, idx, side="right") - 1
        for k in np.unique(part):
            take = part == k
            out[take] = self.parts[k][idx[take] - self.offsets[k]]
        return out
