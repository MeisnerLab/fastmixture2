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
    for X in X["parts"] if isinstance(X, dict) else (X,):
        if X is None or X.flags.writeable:
            continue
        while X is not None and not isinstance(X, np.memmap):
            X = getattr(X, "base", None)
        if X is not None and X.mode == "r":
            try:
                X._mmap.madvise(a)
            except (AttributeError, OSError, ValueError):
                pass


### Describe an array or partitioned packed panel without reading it
def layout(X):
    if isinstance(X, dict):
        return X["shape"], X["parts"][0].dtype, X["size"]
    return X.shape, X.dtype, X.nbytes


### Retain mapped chromosomes and one native address per marker
def packedFiles(parts):
    import numpy as np

    parts = tuple(parts)
    if not parts or any(
        not isinstance(x, np.ndarray)
        or x.dtype != np.uint8
        or x.ndim != 2
        or not x.flags.c_contiguous
        or min(x.shape) == 0
        or x.shape[1] != parts[0].shape[1]
        for x in parts
    ):
        raise ValueError("Packed files require nonempty contiguous uint8 rows of equal width")
    off = (0, *accumulate(x.shape[0] for x in parts))
    shape = (off[-1], parts[0].shape[1])
    rows = np.empty(shape[0], dtype=np.uintp)
    for b, x in zip(off[:-1], parts, strict=True):
        for j in range(0, len(x), 4096):
            e = min(j + 4096, len(x))
            rows[b + j : b + e] = x.ctypes.data + np.arange(j, e, dtype=np.uintp) * x.shape[1]
    rows.flags.writeable = False
    return {"parts": parts, "off": off, "shape": shape, "size": shape[0] * shape[1], "rows": rows}


### Copy consecutive rows directly into the destination buffer
def copyRows(X, out, b=0):
    import numpy as np

    if not isinstance(X, dict):
        np.copyto(out, X[b : b + out.shape[0]])
        return out
    shape, dt, _ = layout(X)
    if out.shape[1:] != shape[1:] or out.dtype != dt:
        raise ValueError("Packed row output has incompatible dimensions or dtype")
    for j, x in blocks(X, b, b + out.shape[0]):
        np.copyto(out[j : j + len(x)], x)
    return out


### Yield source views within one partitioned marker window
def blocks(X, b, e):
    if not 0 <= b <= e <= X["shape"][0]:
        raise IndexError("Packed row range is outside the panel")
    off = X["off"]
    j, k = b, bisect_right(off, b) - 1
    while j < e:
        end = min(e, off[k + 1])
        yield j - b, X["parts"][k][j - off[k] : end - off[k]]
        j, k = end, k + 1


### Gather selected rows directly into an optional output buffer
def takeRows(X, idx, out=None):
    import numpy as np

    if not isinstance(X, dict):
        return np.take(X, idx, axis=0, out=out, mode="clip") if out is not None else X[idx]
    shape, dt, _ = layout(X)
    off = X["off"]
    idx = np.asarray(idx)
    if idx.ndim != 1 or idx.dtype.kind not in "iu":
        raise IndexError("Packed row indices must be a one-dimensional integer array")
    if np.any(idx >= shape[0]):
        raise IndexError("Packed row index is outside the panel")
    idx = idx.astype(np.int64, copy=True)
    idx[idx < 0] += shape[0]
    if np.any(idx < 0):
        raise IndexError("Packed row index is outside the panel")
    shape = (len(idx), shape[1])
    if out is None:
        out = np.empty(shape, dtype=dt)
    elif out.shape != shape or out.dtype != dt:
        raise ValueError("Packed row output has incompatible dimensions or dtype")
    if np.all(idx[1:] >= idx[:-1]):
        for k, x in enumerate(X["parts"]):
            b, e = np.searchsorted(idx, off[k : k + 2])
            if b < e:
                np.take(x, idx[b:e] - off[k], axis=0, out=out[b:e], mode="clip")
        return out
    part = np.searchsorted(off, idx, side="right") - 1
    for k in np.unique(part):
        take = part == k
        out[take] = X["parts"][k][idx[take] - off[k]]
    return out
