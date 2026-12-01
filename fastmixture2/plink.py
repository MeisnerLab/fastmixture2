"""Ordered PLINK inputs and bounded access to partitioned packed rows."""

__author__ = "Jonas Meisner"

import mmap
import os
import sys
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import accumulate

_HOST_RAM = None


### Keep the tightest positive memory limit below the unlimited sentinel
def _minLimit(cap, val):
    return val if 0 < val < (1 << 60) and (not cap or val < cap) else cap


### Read one positive integer limit below the unlimited sentinel
def _readLimit(pth):
    val = _readNonNeg(pth)
    return val if val else 0


### Yield one cgroup path and its ancestors up to the hierarchy root
def _cgroupAncestors(root, rel):
    cur = os.path.join(root, rel) if rel else root
    while True:
        yield cur
        if cur == root:
            break
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt


### Discover cgroup v2 and v1 memory mount points and mount roots
def _cgroupMounts():
    v2, v1 = [], []
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as src:
            for line in src:
                info, sep, fs = line.partition(" - ")
                if not sep:
                    continue
                head = info.split()
                tail = fs.split()
                if len(head) < 5 or len(tail) < 3:
                    continue
                root, mount = head[3], head[4]
                for code, val in (
                    (r"\040", " "),
                    (r"\011", "\t"),
                    (r"\012", "\n"),
                    (r"\134", "\\"),
                ):
                    root = root.replace(code, val)
                    mount = mount.replace(code, val)
                kind, opts = tail[0], tail[2].split(",")
                if kind == "cgroup2":
                    v2.append((mount, root.lstrip("/")))
                elif kind == "cgroup" and "memory" in opts:
                    v1.append((mount, root.lstrip("/")))
    except (OSError, UnicodeError):
        pass
    if not v2:
        v2.append(("/sys/fs/cgroup", ""))
    if not v1:
        v1.append(("/sys/fs/cgroup/memory", ""))
    return v2, v1


### Strip a nested cgroup mount root prefix when present
def _cgroupRelative(rel, mroot):
    if not mroot:
        return rel
    if rel == mroot:
        return ""
    pref = mroot + "/"
    return rel[len(pref) :] if rel.startswith(pref) else rel


### Yield active Linux cgroup memory hierarchy version and ancestor paths
def _cgroupDirs():
    if not sys.platform.startswith("linux"):
        return
    try:
        with open("/proc/self/cgroup", encoding="utf-8", errors="surrogateescape") as src:
            lines = src.read().splitlines()
    except (OSError, UnicodeError):
        return
    v2_mounts, v1_mounts = _cgroupMounts()
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, ctrl, rel = parts
        rel = rel.lstrip("/")
        if ctrl == "":
            # Walk cgroup v2 ancestors to capture parent slice caps
            ver, mounts = 2, v2_mounts
        elif "memory" in ctrl.split(","):
            # Walk cgroup v1 ancestors so container root mounts still report their cap
            ver, mounts = 1, v1_mounts
        else:
            continue
        for mount, mroot in mounts:
            sub = _cgroupRelative(rel, mroot)
            if (
                mroot
                and rel
                and rel != mroot
                and not rel.startswith(mroot + "/")
                and not os.path.isdir(os.path.join(mount, sub))
            ):
                continue
            for cur in _cgroupAncestors(mount, sub):
                yield ver, cur


### Query Linux cgroup v2 or v1 memory limits for the active process
def _cgroupRamBytes():
    cap = 0
    for ver, cur in _cgroupDirs():
        if ver == 2:
            for name in ("memory.max", "memory.high"):
                cap = _minLimit(cap, _readLimit(os.path.join(cur, name)))
        else:
            cap = _minLimit(cap, _readLimit(os.path.join(cur, "memory.limit_in_bytes")))
            st = _readStatValues(os.path.join(cur, "memory.stat"), ("hierarchical_memory_limit",))
            if "hierarchical_memory_limit" in st:
                cap = _minLimit(cap, st["hierarchical_memory_limit"])
    return cap


### Parse a memory value with an optional binary unit suffix
def _parseBytes(raw, scale):
    if not raw:
        return 0
    s = raw.strip().lower()
    for suf, mult in (
        ("tib", 1 << 40),
        ("gib", 1 << 30),
        ("mib", 1 << 20),
        ("kib", 1 << 10),
        ("ti", 1 << 40),
        ("gi", 1 << 30),
        ("mi", 1 << 20),
        ("ki", 1 << 10),
        ("tb", 1 << 40),
        ("gb", 1 << 30),
        ("mb", 1 << 20),
        ("kb", 1 << 10),
        ("t", 1 << 40),
        ("g", 1 << 30),
        ("m", 1 << 20),
        ("k", 1 << 10),
        ("b", 1),
    ):
        if s.endswith(suf):
            s = s[: -len(suf)].strip()
            scale = mult
            break
    if not s:
        return 0
    if s.isascii() and s.isdigit():
        val = int(s) * scale
    else:
        try:
            num = float(s)
        except ValueError:
            return 0
        if not (0.0 < num < float(1 << 60)):
            return 0
        val = int(num * scale)
    return val if 0 < val < (1 << 60) else 0


### Parse the leading positive integer count from a scheduler environment string
def _parseCount(raw):
    if not raw:
        return 0
    s = raw.strip()
    digits = []
    for ch in s:
        if ch.isascii() and ch.isdigit():
            digits.append(ch)
        else:
            break
    return int("".join(digits)) if digits else 0


### Query scheduler or process address-space memory limits
def _jobRamBytes():
    cap = 0
    for key, scale in (("SLURM_MEM_PER_NODE", 1 << 20), ("PBS_RESC_MEM", 1), ("PBS_MEM", 1)):
        cap = _minLimit(cap, _parseBytes(os.environ.get(key), scale))
    per_cpu = _parseBytes(os.environ.get("SLURM_MEM_PER_CPU"), 1 << 20)
    if per_cpu:
        cpus = _parseCount(os.environ.get("SLURM_CPUS_PER_TASK"))
        if not cpus:
            node_cpus = _parseCount(os.environ.get("SLURM_CPUS_ON_NODE"))
            tasks = max(1, _parseCount(os.environ.get("SLURM_NTASKS_PER_NODE")))
            cpus = max(1, node_cpus // tasks) if node_cpus else 1
        cap = _minLimit(cap, per_cpu * cpus)
    try:
        import resource

        for name in ("RLIMIT_AS", "RLIMIT_DATA"):
            lim = getattr(resource, name, None)
            if lim is not None:
                soft, _ = resource.getrlimit(lim)
                cap = _minLimit(cap, soft)
    except (AttributeError, ImportError, OSError, ValueError):
        pass
    return cap


### Read one non-negative integer below the unlimited sentinel
def _readNonNeg(pth):
    try:
        with open(pth, encoding="utf-8", errors="surrogateescape") as src:
            val = int(src.read().strip())
        return val if 0 <= val < (1 << 60) else None
    except (OSError, UnicodeError, ValueError):
        return None


### Read selected integer fields from a key-value stat file
def _readStatValues(pth, keys):
    out = {}
    want = set(keys)
    try:
        with open(pth, encoding="utf-8", errors="surrogateescape") as src:
            for row in src:
                parts = row.split()
                if len(parts) >= 2 and parts[0] in want:
                    out[parts[0]] = int(parts[1])
                    if len(out) == len(want):
                        break
    except (OSError, UnicodeError, ValueError):
        pass
    return out


### Read live available host memory from Linux procfs
def _procAvailableBytes(pth="/proc/meminfo"):
    vals = {}
    want = {"MemAvailable:", "MemFree:", "Buffers:", "Cached:"}
    try:
        with open(pth, encoding="utf-8", errors="surrogateescape") as src:
            for row in src:
                parts = row.split()
                if len(parts) >= 2 and parts[0] in want:
                    vals[parts[0]] = int(parts[1]) * 1024
                    if "MemAvailable:" in vals:
                        return vals["MemAvailable:"]
    except (OSError, UnicodeError, ValueError):
        return None
    if {"MemFree:", "Buffers:", "Cached:"}.issubset(vals):
        return vals["MemFree:"] + vals["Buffers:"] + vals["Cached:"]
    return None


### Read live non-reclaimable resident memory for the active process on Linux
def _procRssBytes(pth="/proc/self/status"):
    vals = {}
    want = {"VmRSS:", "RssAnon:", "RssShmem:"}
    try:
        with open(pth, encoding="utf-8", errors="surrogateescape") as src:
            for row in src:
                parts = row.split()
                if len(parts) >= 2 and parts[0] in want:
                    vals[parts[0]] = int(parts[1]) * 1024
                    if len(vals) == len(want):
                        break
    except (OSError, UnicodeError, ValueError):
        return None
    if "RssAnon:" in vals:
        return vals["RssAnon:"] + vals.get("RssShmem:", 0)
    return vals.get("VmRSS:")


### Query live available memory inside Linux cgroup v2 or v1 limits
def _cgroupAvailableBytes():
    avail = None
    for ver, cur in _cgroupDirs():
        if ver == 2:
            lim = 0
            for name in ("memory.max", "memory.high"):
                lim = _minLimit(lim, _readLimit(os.path.join(cur, name)))
            if lim <= 0:
                continue
            use = _readNonNeg(os.path.join(cur, "memory.current"))
            if use is None:
                continue
            st = _readStatValues(
                os.path.join(cur, "memory.stat"), ("inactive_file", "slab_reclaimable")
            )
            reclaim = min(use, st.get("inactive_file", 0) + st.get("slab_reclaimable", 0))
        else:
            lim = _readLimit(os.path.join(cur, "memory.limit_in_bytes"))
            st = _readStatValues(
                os.path.join(cur, "memory.stat"),
                ("hierarchical_memory_limit", "total_inactive_file", "inactive_file"),
            )
            if "hierarchical_memory_limit" in st:
                lim = _minLimit(lim, st["hierarchical_memory_limit"])
            if lim <= 0:
                continue
            use = _readNonNeg(os.path.join(cur, "memory.usage_in_bytes"))
            if use is None:
                continue
            reclaim = min(use, st.get("total_inactive_file", st.get("inactive_file", 0)))
        free = max(0, lim - (use - reclaim))
        avail = free if avail is None else min(avail, free)
    return avail


### Query live available host or container memory at allocation boundaries
def availableHostRamBytes():
    if not sys.platform.startswith("linux"):
        return None
    avail = _procAvailableBytes()
    cg = _cgroupAvailableBytes()
    if cg is not None:
        avail = cg if avail is None else min(avail, cg)
    job = _jobRamBytes()
    if job > 0:
        rss = _procRssBytes()
        if rss is not None:
            free = max(0, job - rss)
            avail = free if avail is None else min(avail, free)
    cap = _hostRamBytes()
    if avail is not None and cap > 0:
        avail = min(avail, cap)
    return avail


### Query available host or cgroup memory once for out-of-core page release
def _hostRamBytes():
    global _HOST_RAM
    if _HOST_RAM is None:
        ram = 0
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            size = os.sysconf("SC_PAGE_SIZE")
            ram = int(pages) * int(size) if pages > 0 and size > 0 else 0
        except (AttributeError, OSError, ValueError):
            ram = 0
        for limit in (_cgroupRamBytes(), _jobRamBytes()):
            ram = _minLimit(ram, limit)
        _HOST_RAM = ram
    return _HOST_RAM


### Return the readonly memmap backing an array and its byte offset inside the mapping
def _mappedBase(X, np):
    if X is None or X.flags.writeable or not X.flags.c_contiguous:
        return None, 0
    mm, cur = None, X
    while cur is not None:
        if isinstance(cur, np.memmap):
            mm = cur
        cur = getattr(cur, "base", None)
    if mm is None or mm.mode != "r":
        return None, 0
    gran = getattr(mmap, "ALLOCATIONGRANULARITY", getattr(mmap, "PAGESIZE", 0))
    base = int(mm.offset) % gran if gran > 0 else int(mm.offset)
    off = base + int(X.ctypes.data - mm.ctypes.data)
    return (mm, off) if off >= 0 else (None, 0)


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
    for part in X["parts"] if isinstance(X, dict) else (X,):
        mm, _ = _mappedBase(part, np)
        if mm is not None:
            try:
                mm._mmap.madvise(a)
            except (AttributeError, OSError, ValueError):
                pass


### Compute the byte stride of one leading-axis row
def _rowBytes(shape, dt):
    row = dt.itemsize
    for dim in shape[1:]:
        row *= dim
    return row


### Hint sequential or sparse-random access over readonly file-backed arrays
@contextmanager
def mappedStream(X, np=None, random=False):
    if np is None:
        import numpy as np
    advise = True
    if random:
        shape, dt, _ = layout(X)
        row = _rowBytes(shape, dt)
        page = getattr(mmap, "PAGESIZE", 4096) or 4096
        if row <= page:
            mappedAdvice(X, np, "MADV_RANDOM")
        else:
            # Keep normal intra-row readahead when each marker row spans multiple OS pages
            advise = False
    else:
        mappedAdvice(X, np, "MADV_SEQUENTIAL")
    try:
        yield
    finally:
        if advise:
            mappedAdvice(X, np, "MADV_NORMAL")


### Check whether an array or partitioned panel is strictly readonly file-mapped
def isReadonlyMapped(X, np=None):
    if X is None:
        return False
    if np is None:
        import numpy as np
    parts = X["parts"] if isinstance(X, dict) else (X,)
    return bool(parts) and all(_mappedBase(part, np)[0] is not None for part in parts)


### Check whether a readonly mapped panel exceeds half of physical RAM
def mappedExceedsRam(X, threshold=None, np=None):
    if not isReadonlyMapped(X, np):
        return False
    size = layout(X)[2]
    if threshold is None:
        ram = _hostRamBytes()
        if ram <= 0:
            return False
        threshold = ram // 2
    return size > threshold


### Release completed page-aligned row spans on readonly mappings exceeding RAM
def mappedRelease(X, b, e, np=None, threshold=None, checked=False):
    a = getattr(mmap, "MADV_DONTNEED", None)
    page = getattr(mmap, "PAGESIZE", 0)
    if a is None or page <= 0 or b >= e or (not checked and not mappedExceedsRam(X, threshold, np)):
        return
    if np is None:
        import numpy as np
    spans = tuple(part for _, part in blocks(X, b, e)) if isinstance(X, dict) else (X[b:e],)
    mask = ~(page - 1)
    for part in spans:
        mm, off = _mappedBase(part, np)
        if mm is None or part.nbytes < page:
            continue
        lo = (off + page - 1) & mask
        hi = (off + part.nbytes) & mask
        if hi > lo:
            try:
                mm._mmap.madvise(a, lo, hi - lo)
            except (AttributeError, OSError, ValueError):
                pass


### Choose a byte-bounded marker slab width for out-of-core streaming
def mappedSlabRows(X, cap=256 << 20, max_rows=65_536):
    shape, _, size = layout(X)
    m = shape[0]
    if m <= 0:
        return 1
    row = max(1, size // m)
    return max(1, min(m, max_rows, max(1, cap // row)))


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


### Copy sorted indices by coalescing contiguous runs when profitable
def _takeSorted(src, idx, out, np):
    n = len(idx)
    if n > 4:
        cuts = np.flatnonzero(idx[1:] - idx[:-1] != 1) + 1
        if len(cuts) * 4 < n:
            pos = 0
            for end in (*cuts, n):
                end = int(end)
                a = int(idx[pos])
                np.copyto(out[pos:end], src[a : a + (end - pos)])
                pos = end
            return out
    return np.take(src, idx, axis=0, out=out)


### Determine bounded worker threads for concurrent mapped row gathers
def _gatherWorkers(n):
    try:
        from fastmixture2 import shared

        workers = max(1, int(shared.getThreads()))
    except Exception:
        raw = os.environ.get("OMP_NUM_THREADS", "1").split(",", 1)[0].strip()
        try:
            workers = max(1, int(raw))
        except ValueError:
            workers = 1
    return min(8, workers, n // 32)


### Check whether a readonly mapped gather warrants concurrent workers
def _useParallelGather(X, n, row, np):
    return n >= 256 and row >= 4096 and n * row >= (16 << 20) and isReadonlyMapped(X, np)


### Gather large readonly mapped row sets concurrently across storage queue depth
def _takeMappedParallel(tasks, np, sorted_idx=False):
    total = sum(len(idx) for _, idx, _ in tasks)
    workers = _gatherWorkers(total)
    if workers <= 1:
        for src, idx, dst in tasks:
            if sorted_idx:
                _takeSorted(src, idx, dst, np)
            else:
                np.take(src, idx, axis=0, out=dst)
        return
    step = max(32, (total + workers - 1) // workers)
    jobs = []

    def run(src, idx, dst):
        if sorted_idx:
            _takeSorted(src, idx, dst, np)
        else:
            np.take(src, idx, axis=0, out=dst)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for src, idx, dst in tasks:
            n = len(idx)
            for b in range(0, n, step):
                e = min(b + step, n)
                jobs.append(pool.submit(run, src, idx[b:e], dst[b:e]))
        for job in jobs:
            job.result()


### Gather selected rows directly into an optional output buffer
def takeRows(X, idx, out=None, parallel=True):
    import numpy as np

    if not isinstance(X, dict):
        if out is not None and type(X) not in (np.ndarray, np.memmap):
            np.copyto(out, X[idx])
            return out
        if out is None:
            if isinstance(X, np.memmap) and isReadonlyMapped(X, np):
                arr = np.asarray(idx)
                row = _rowBytes(X.shape, X.dtype)
                if (
                    parallel
                    and arr.ndim == 1
                    and arr.dtype.kind in "iu"
                    and _useParallelGather(X, len(arr), row, np)
                    and (arr.dtype.kind == "u" or int(np.min(arr)) >= 0)
                    and int(np.max(arr)) < len(X)
                ):
                    out = np.empty((len(arr), *X.shape[1:]), dtype=X.dtype)
                    sorted_idx = bool(np.all(arr[1:] >= arr[:-1]))
                    _takeMappedParallel(((X, arr, out),), np, sorted_idx=sorted_idx)
                    return out
            return X[idx]
        arr = np.asarray(idx)
        if (
            isinstance(out, np.ndarray)
            and arr.ndim == 1
            and arr.dtype.kind in "iu"
            and len(arr) > 4
            and out.shape == (len(arr), *X.shape[1:])
            and out.flags.writeable
            and not np.may_share_memory(X, out)
            and not np.may_share_memory(arr, out)
        ):
            sorted_idx = bool(np.all(arr[1:] >= arr[:-1]))
            in_bounds = (
                (arr.dtype.kind == "u" or int(arr[0]) >= 0) and int(arr[-1]) < len(X)
                if sorted_idx
                else (arr.dtype.kind == "u" or int(np.min(arr)) >= 0) and int(np.max(arr)) < len(X)
            )
            row = _rowBytes(X.shape, X.dtype)
            if (
                parallel
                and in_bounds
                and out.flags.c_contiguous
                and _useParallelGather(X, len(arr), row, np)
            ):
                _takeMappedParallel(((X, arr, out),), np, sorted_idx=sorted_idx)
                return out
            if sorted_idx and in_bounds:
                return _takeSorted(X, arr, out, np)
        return np.take(X, idx, axis=0, out=out)
    shape, dt, _ = layout(X)
    off = X["off"]
    idx = np.asarray(idx)
    if idx.ndim != 1 or idx.dtype.kind not in "iu":
        raise IndexError("Packed row indices must be a one-dimensional integer array")
    if np.any(idx >= shape[0]):
        raise IndexError("Packed row index is outside the panel")
    if idx.dtype.kind == "i" and np.any(idx < 0):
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
        tasks = []
        for k, x in enumerate(X["parts"]):
            b, e = np.searchsorted(idx, off[k : k + 2])
            if b < e:
                tasks.append((x, idx[b:e] - off[k], out[b:e]))
        if (
            parallel
            and out.flags.c_contiguous
            and not np.may_share_memory(idx, out)
            and _useParallelGather(X, len(idx), shape[1], np)
        ):
            _takeMappedParallel(tasks, np, sorted_idx=True)
        else:
            for x, sub, dst in tasks:
                _takeSorted(x, sub, dst, np)
        return out
    part = np.searchsorted(off, idx, side="right") - 1
    for k in np.unique(part):
        take = part == k
        out[take] = X["parts"][k][idx[take] - off[k]]
    return out
