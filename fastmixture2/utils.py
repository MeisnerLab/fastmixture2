"""Genomic input and randomized-SVD/ALS initialization."""

__author__ = "Jonas Meisner"

import errno
import gzip
import json
import mmap
import os
import shutil
import struct
import tempfile
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext, suppress
from copy import deepcopy
from functools import partial
from io import BytesIO, StringIO, TextIOWrapper
from itertools import chain, islice, zip_longest
from numbers import Integral
from os.path import getsize

import numpy as np

from fastmixture2 import defaults, kernels, plink, shared, sqp, svd
from fastmixture2.kernels import (
    genotypeShape,
    isFoldMasked,
    isLikelihood,
    likelihoodData,
    nativeData,
    packedGenotypes,
    packedRows,
    validateStorage,
)

_BASE_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}
_KERNEL_DIMENSION_LIMIT = np.iinfo(np.int32).max
_BUCKET_FS = (
    "gcsfuse",
    "s3fs",
    "goofys",
    "rclone",
    "blobfuse",
    "geesefs",
    "dxfuse",
    "mountpoint-s3",
    "mount-s3",
    "juicefs",
    "ossfs",
    "alluxio",
    "fusion",
    "s3backer",
    "s3ql",
    "yas3fs",
    "cloudfuse",
    "objectivefs",
    "cosfs",
    "obsfs",
    "cvmfs",
    "sshfs",
)
_NETWORK_FS = (
    "lustre",
    "gpfs",
    "nfs",
    "nfs4",
    "beegfs",
    "ceph",
    "panfs",
    "cifs",
    "smb3",
    "glusterfs",
    "wekafs",
    "weka",
    "afs",
    "orangefs",
    "pvfs2",
)


### Read mount types once for a batch of path checks
def _mountTable():
    rows = {}
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as src:
            for line in src:
                info, sep, fs = line.partition(" - ")
                if not sep:
                    continue
                head = info.split()
                if len(head) < 5:
                    continue
                i, p, _, _, mount = head[:5]
                for code, val in (
                    (r"\040", " "),
                    (r"\011", "\t"),
                    (r"\012", "\n"),
                    (r"\134", "\\"),
                ):
                    mount = mount.replace(code, val)
                rows[i] = p, mount, " ".join(fs.split()[:2]).lower()
    except (OSError, UnicodeError):
        pass

    # A child at the same path covers its parent and the parent's other mounts
    over = {p: i for i, (p, m, _) in rows.items() if p != i and p in rows and rows[p][1] == m}
    mounts = {}
    for i, (p, m, fs) in rows.items():
        if i in over:
            continue
        while over and p in rows and p != i:
            if p in over and over[p] != i:
                break
            i, p = p, rows[p][0]
        else:
            mounts[m] = fs
    return mounts


### Identify the nearest containing mount
def _scratchKind(dr, mounts=None):
    mounts = _mountTable() if mounts is None else mounts
    while mounts:
        if dr in mounts:
            return mounts[dr]
        parent = os.path.dirname(dr)
        if parent == dr:
            break
        dr = parent
    return ""


### Check whether a mount filesystem string names a bucket fuse driver
def _isBucketKind(kind):
    fs, sep, _ = kind.partition(" ")
    if sep and fs not in ("fuse", "fuse3") and not fs.startswith("fuse."):
        return False
    return any(name in kind for name in _BUCKET_FS)


### Check whether a mount filesystem string names a shared network filesystem
def _isNetworkKind(kind):
    fs = kind.split(" ", 1)[0]
    return fs in _NETWORK_FS or fs.removeprefix("fuse.") in _NETWORK_FS


### Flush one file descriptor while tolerating non-POSIX FUSE and NFS backends
def _fsyncFd(fd, readonly=False):
    ignore = {errno.EINVAL, errno.ENOTSUP, errno.ENOSYS, errno.EOPNOTSUPP}
    if readonly:
        ignore.update((errno.EBADF, errno.EPERM, errno.EROFS, errno.EACCES))
    try:
        os.fsync(fd)
    except OSError as err:
        if err.errno not in ignore:
            raise


### Drop written page-cache ranges on Linux to protect cgroup memory budgets
def _fadviseDrop(fd, end, state=0, final=False):
    drop = getattr(os, "POSIX_FADV_DONTNEED", None)
    evicted, queued = state if isinstance(state, tuple) else (state, state)
    page = getattr(mmap, "PAGESIZE", 4096) or 4096
    target = end if final else (end // page) * page
    if drop is not None:
        if queued > evicted:
            try:
                os.posix_fadvise(fd, evicted, queued - evicted, drop)
            except (AttributeError, OSError):
                pass
            evicted = queued
        if target > queued:
            try:
                os.posix_fadvise(fd, queued, target - queued, drop)
            except (AttributeError, OSError):
                pass
            queued = target
    else:
        evicted = max(evicted, queued)
        queued = max(queued, target)
    return (evicted, queued)


### Open one gzipped stream with a 4 MiB sequential read buffer
@contextmanager
def _openGzip(pth):
    with open(pth, "rb", buffering=4 << 20) as raw, gzip.open(raw, "rb") as src:
        yield src


### Identify bucket-backed paths before mapping their contents
def _bucketPath(pth, mounts=None):
    return _isBucketKind(_scratchKind(os.path.realpath(pth), mounts))


### Describe local files strictly and network or bucket objects cleanly across nodes
def fileKey(pth, mounts=None):
    st = os.stat(pth)
    real = os.path.realpath(pth)
    key = {"path": real, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    mounts = _mountTable() if mounts is None else mounts
    if not _bucketPath(pth, mounts):
        if not _isNetworkKind(_scratchKind(real, mounts)):
            key["device"] = st.st_dev
        key.update(inode=st.st_ino, ctime_ns=st.st_ctime_ns)
    return key


### Capture file identities against one mount table
def fileKeys(paths):
    mounts = _mountTable()
    return [fileKey(pth, mounts) for pth in paths]


### Report the first changed field in a captured file identity
def checkKey(old, new, message, pth):
    for name, val in old.items():
        if new.get(name) != val:
            raise ValueError(f"{message}: {pth} ({name}: {val!r} -> {new.get(name)!r})")


### Check files still used by the analysis without reading their contents
def checkFiles(files, message):
    mounts = _mountTable()
    for pth, key in files:
        try:
            cur = fileKey(pth, mounts)
        except OSError as err:
            raise ValueError(f"{message}: {pth} (unavailable: {err.strerror or err})") from err
        checkKey(key, cur, message, pth)


### Select scratch storage and check available space
def _scratch(create, size, run, reserve=0, **kw):
    opt = {} if run is None else run
    explicit = (
        os.environ.get("TMPDIR"),
        os.environ.get("SLURM_TMPDIR"),
        os.environ.get("PBS_JOBFS"),
        os.environ.get("LS_JOBTMP"),
        os.environ.get("LOCAL_SCRATCH"),
        os.environ.get("SCRATCH_LOCAL"),
        os.environ.get("JOB_TMPDIR"),
    )
    fallback = (
        opt.get("scratch"),
        os.getcwd,
        tempfile.gettempdir,
        "/tmp",
        "/var/tmp",
        partial(os.path.expanduser, "~"),
    )
    seen, errors, deferred, ram_deferred = set(), [], [], []
    mounts = _mountTable()
    need = (0 if size is None else size) + reserve + (64 << 20)

    # Attempt to create scratch storage inside one resolved directory
    def tryDir(dr, ram_cap=False, ram_backed=False):
        try:
            avail = shutil.disk_usage(dr).free
            if ram_cap:
                avail_ram = plink.availableHostRamBytes()
                if avail_ram is not None:
                    avail = min(avail, avail_ram // 2)
                else:
                    ram = plink._hostRamBytes()
                    if ram > 0:
                        avail = min(avail, ram // 2)
            if avail < need:
                errors.append(f"{dr} (insufficient space)")
                return None
            out = create(dir=dr, **kw)
        except OSError as err:
            errors.append(f"{dr} ({err.strerror or err})")
            return None
        log = opt.get("scratch_log", opt.get("log"))
        if log is not None and size != 0:
            msg = f"Scratch: {dr}"
            if size is not None:
                msg += f" | {size / (1 << 30):.2f} GiB"
            try:
                log(msg)
            except BaseException:
                with out:
                    raise
        dirs = opt.get("scratch_dirs")
        if dirs is not None:
            dirs.append((dr, ram_backed or ram_cap))
        return out

    for prefer, group in ((True, explicit), (False, fallback)):
        for entry in group:
            if not entry:
                continue
            name = getattr(entry, "__name__", "home") if callable(entry) else os.fspath(entry)
            try:
                dr = os.path.realpath(entry() if callable(entry) else entry)
            except OSError as err:
                errors.append(f"{name} ({err.strerror or err})")
                continue
            if dr in seen:
                continue
            seen.add(dr)
            kind = _scratchKind(dr, mounts)
            if _isBucketKind(kind):
                errors.append(f"{dr} (bucket mount)")
                continue
            ram_backed = kind.split(" ", 1)[0] in ("tmpfs", "ramfs")
            if ram_backed and (size is None or size > 64 << 20):
                ram_deferred.append(dr)
                continue
            if not prefer and _isNetworkKind(kind):
                deferred.append(dr)
                continue
            out = tryDir(dr, ram_backed=ram_backed)
            if out is not None:
                return out
    for dr in deferred:
        out = tryDir(dr)
        if out is not None:
            return out
    for dr in ram_deferred:
        out = tryDir(dr, ram_cap=True)
        if out is not None:
            return out
    space = "" if size is None else f" for {need / (1 << 30):.2f} GiB"
    raise OSError(f"No usable scratch storage{space}. Tried: " + " | ".join(errors))


### Open a temporary file on verified local scratch storage
def _scratchFile(size=0, run=None, reserve=0, **kw):
    return _scratch(tempfile.TemporaryFile, size, run, reserve, **kw)


### Create a temporary directory on verified local scratch storage
def _scratchDir():
    return _scratch(tempfile.TemporaryDirectory, None, None, prefix=".fastmixture2-output-")


### Remove a temporary file if present
def _removeFile(pth):
    with suppress(FileNotFoundError):
        os.unlink(pth)


### Reserve a temporary file with standard permissions beside its target
def _tempFile(pth, suffix=".tmp"):
    pth = os.path.abspath(pth)
    dr = os.path.dirname(pth)
    os.makedirs(dr, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    while True:
        tmp = os.path.join(dr, f".{os.path.basename(pth)}.{uuid.uuid4().hex}{suffix}")
        try:
            return os.open(tmp, flags, 0o666), tmp
        except FileExistsError:
            continue


### Wrap a reserved descriptor while closing and unlinking on failure
def _fdopenTemp(fd, tmp, mode, **kwargs):
    try:
        return os.fdopen(fd, mode, **kwargs)
    except BaseException:
        os.close(fd)
        _removeFile(tmp)
        raise


### Upload a completed file sequentially before publishing it
def _copyTemp(src, pth, suffix=".tmp"):
    fd, tmp = _tempFile(pth, suffix)
    try:
        with _fdopenTemp(fd, tmp, "wb") as out:
            shutil.copyfileobj(src, out, 16 << 20)
            out.flush()
            _fsyncFd(out.fileno())
    except BaseException:
        _removeFile(tmp)
        raise
    return tmp


### Close a NumPy memmap backing descriptor when present
def _closeMapped(X):
    if isinstance(X, dict):
        for part in X.get("parts", ()):
            _closeMapped(part)
        return
    mm = getattr(X, "_mmap", None)
    if mm is not None:
        with suppress(OSError):
            mm.close()


### Check native and CUDA dimension limits
def _validateDimensions(M, N):
    if M <= 0 or N <= 0:
        raise ValueError("Genotype dimensions must be positive")
    if M > _KERNEL_DIMENSION_LIMIT or N > _KERNEL_DIMENSION_LIMIT:
        raise ValueError("Genotype dimensions exceed the signed 32-bit kernel limit")


### Count and validate one PLINK metadata table
def _plinkRowCount(pth, fields, name, ref=None):
    state = np.zeros(3, dtype=np.intp)
    last = "\n"
    try:
        with (
            open(pth, "r", buffering=1024 * 1024, encoding="utf-8-sig")
            if ref is None
            else TextIOWrapper(BytesIO(ref), encoding="utf-8-sig")
        ) as src:
            while block := src.read(1 << 20):
                bad = shared.textRows(block, state, fields)
                if bad:
                    raise ValueError(f"Invalid {name} row {-bad}")
                last = block[-1]
        if last != "\n":
            bad = shared.textRows("\n", state, fields)
            if bad:
                raise ValueError(f"Invalid {name} row {-bad}")
    except UnicodeDecodeError as err:
        raise ValueError(f"Invalid text encoding in PLINK .{name.lower()} file") from err
    return int(state[0])


### Verify identical sample IDs and order across FAM files
def _sameSamples(a, b, raw=None):
    # Skip reparsing identical copies of the validated FAM
    with open(a, "rb") if raw is None else BytesIO(raw) as ref, open(b, "rb") as src:
        while block := ref.read(1 << 20):
            if block != src.read(len(block)):
                break
        else:
            if not src.read(1):
                return
    try:
        with (
            open(a, encoding="utf-8-sig")
            if raw is None
            else TextIOWrapper(BytesIO(raw), encoding="utf-8-sig") as ref,
            open(b, encoding="utf-8-sig") as src,
        ):
            for i, (x, y) in enumerate(zip_longest(ref, src), start=1):
                if x is None or y is None:
                    raise ValueError(f"PLINK sample counts differ in {b}")
                x, y = x.split(), y.split()
                if len(y) != 6:
                    raise ValueError(f"Invalid FAM row {i} in {b}")
                if x[:2] != y[:2]:
                    raise ValueError(f"PLINK sample IDs or order differ in {b} at row {i}")
    except UnicodeDecodeError as err:
        raise ValueError("Invalid text encoding in PLINK .fam file") from err


### Read ordered packed inputs with automatic bucket staging
def readPlink(bfile, run=None):
    pfx = plink.prefixes(bfile)
    fam = f"{pfx[0]}.fam"
    raw = None
    if len(pfx) > 1 and getsize(fam) <= defaults.INPUT_COPY_BYTES:
        # Reuse a bounded copy of the reference FAM across chromosomes
        with open(fam, "rb") as src:
            raw = src.read(defaults.INPUT_COPY_BYTES + 1)
        if len(raw) > defaults.INPUT_COPY_BYTES:
            raw = None
    N = _plinkRowCount(fam, 6, "FAM", raw)
    if N == 0:
        raise ValueError("PLINK .fam file contains no samples")
    L = (N + 3) // 4
    sizes, seen, seen_paths, M = [], set(), set(), 0
    mounts = _mountTable()
    for i, name in enumerate(pfx):
        if i:
            _sameSamples(fam, f"{name}.fam", raw)
        bed = f"{name}.bed"
        with open(bed, "rb") as src:
            if src.read(3) != b"\x6c\x1b\x01":
                raise ValueError("Invalid SNP-major PLINK .bed file")
            st = os.fstat(src.fileno())
        size = st.st_size - 3
        if size % L != 0:
            raise ValueError("PLINK .bed size does not match the .fam sample count")
        m = size // L
        if m == 0:
            raise ValueError("PLINK .bed file contains no markers")
        M += m
        _validateDimensions(M, N)
        if _plinkRowCount(f"{name}.bim", 6, "BIM") != m:
            raise ValueError("PLINK .bim marker count does not match the .bed file")
        if len(pfx) > 1:
            real = os.path.realpath(bed)
            if real in seen_paths:
                raise ValueError("PLINK BED inputs must be distinct files")
            seen_paths.add(real)
            if st.st_ino != 0:
                key = st.st_dev, st.st_ino
                if key in seen and not _bucketPath(bed, mounts):
                    raise ValueError("PLINK BED inputs must be distinct files")
                seen.add(key)
        sizes.append(size)
    del raw
    mapped = len(pfx) > 1 or sizes[0] >= defaults.MEMMAP_THRESHOLD_BYTES
    bucket = tuple(os.path.realpath(f"{p}.bed") for p in pfx if _bucketPath(f"{p}.bed", mounts))
    keys = [(pth, fileKey(pth, mounts)) for pth in bucket]
    stage_fd = False
    if mapped and len(pfx) > 1 and not bucket:
        try:
            import resource

            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            need_fd = len(pfx) + 64
            if 0 < soft < need_fd:
                target = need_fd if hard < 0 else min(hard, need_fd)
                if target > soft:
                    with suppress(OSError, ValueError):
                        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
                        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
                if 0 < soft < need_fd:
                    stage_fd = True
        except (AttributeError, ImportError, OSError, ValueError):
            pass
    if mapped and (bucket or stage_fd):
        G, q_nrm, M, N = _localPlink(pfx, sizes, N, run)
    else:
        parts = []
        try:
            for name, size in zip(pfx, sizes, strict=True):
                bed = f"{name}.bed"
                if mapped:
                    B = np.memmap(bed, mode="r", dtype=np.uint8, offset=3, shape=(size // L, L))
                else:
                    with open(bed, "rb") as src:
                        src.seek(3)
                        B = np.fromfile(src, dtype=np.uint8, count=size)
                        if B.size != size or src.read(1):
                            raise OSError(f"PLINK input changed while reading: {bed}")
                        B = B.reshape(size // L, L)
                parts.append(B)
        except BaseException:
            for part in parts:
                _closeMapped(part)
            raise
        B = parts[0] if len(parts) == 1 else plink.packedFiles(parts)
        del parts
        G = packedGenotypes(B, N, mapped=mapped)
        del B
        try:
            q_nrm = np.empty(N)
            f = np.empty(M, dtype=np.float32)
            release = mapped and plink.mappedExceedsRam(G["data"], np=np)
            with plink.mappedStream(G["data"], np) if mapped else nullcontext():
                if release:
                    q_nrm.fill(0.0)
                    tmp = np.empty(N)
                    scratch = shared.inspectScratch(N)
                    for b, e, B, _, rows in kernels._mappedSlabs(G, M):
                        shared.inspectPackedRows(
                            B, f[b:e], tmp, N, -1.0, rows=rows, scratch=scratch
                        )
                        q_nrm += tmp
                else:
                    shared.inspectPackedRows(nativeData(G), f, q_nrm, N, -1.0, rows=packedRows(G))
            G["freq"] = f
        except BaseException:
            _closeMapped(G["data"])
            raise
    if bucket:
        try:
            checkFiles(keys, "PLINK input changed while reading")
        except BaseException:
            _closeMapped(G["data"])
            raise
        G["staged"] = bucket
    return G, q_nrm, M, N


### Budget temporary space alongside a staged input
def _inputReserve(M, row, size, run):
    m = defaults.initializationMarkerCount(M)
    reserve = min(size, 1 << 30)
    if m < M and (run is None or run.get("reserve_subset", True)):
        reserve += m * row
    return reserve


### Write a complete contiguous buffer to an unbuffered binary file
def _writeAll(out, X):
    view = memoryview(X).cast("B")
    while view:
        n = out.write(view)
        if n is None or n <= 0:
            return False
        view = view[n:]
    return True


### Stage bucket-backed packed rows once for every analysis mode
def _localPlink(pfx, sizes, N, run):
    L = (N + 3) // 4
    size = sum(sizes)
    M = size // L
    reserve = _inputReserve(M, L, size, run)
    with _scratchFile(
        size, run, reserve=reserve, prefix=".fastmixture2-input-", buffering=0
    ) as out:
        r = min(M, max(1, defaults.INPUT_COPY_BYTES // L))
        B = np.empty((r, L), np.uint8)
        f, nrm, tmp = np.empty(M, np.float32), np.zeros(N), np.empty(N)
        scratch = shared.inspectScratch(N)
        ram = plink._hostRamBytes()
        drop = ram > 0 and size > ram // 2
        b = dropped = 0
        for name, n in zip(pfx, sizes, strict=True):
            with open(f"{name}.bed", "rb", buffering=4 << 20) as src:
                if src.read(3) != b"\x6c\x1b\x01":
                    raise ValueError("Invalid SNP-major PLINK .bed file")
                for j in range(0, n // L, r):
                    m = min(r, n // L - j)
                    X = B[:m]
                    if src.readinto(X) != X.nbytes or not _writeAll(out, X):
                        raise OSError(f"Incomplete local BED copy: {name}.bed")
                    shared.inspectPackedRows(X, f[b : b + m], tmp, N, -1.0, scratch=scratch)
                    nrm += tmp
                    b += m
                    if drop:
                        dropped = _fadviseDrop(out.fileno(), b * L, dropped)
                if src.read(1):
                    raise OSError(f"PLINK BED size changed while copying: {name}.bed")
        if drop:
            _fadviseDrop(out.fileno(), size, dropped, final=True)
        del B, X, tmp
        B = np.memmap(out, mode="r", dtype=np.uint8, shape=(M, L))
    G = packedGenotypes(B, N, mapped=True)
    G["freq"] = f
    if run is not None and (log := run.get("scratch_log", run.get("log"))) is not None:
        log("Input cache: local packed BED rows")
    return G, nrm, M, N


### Stream concatenated BIM metadata in the supplied file order
def _bimLines(bfile):
    for pfx in plink.prefixes(bfile):
        with open(f"{pfx}.bim", buffering=1024 * 1024, encoding="utf-8-sig") as src:
            yield from src


### Select a marker block and physical chromosome segments
def bootBlock(bfile, M, block=None):
    if block is not None and not 1 <= block <= M:
        raise ValueError("Bootstrap block length must be within 1..M")
    if bfile is None:
        if block is None:
            raise ValueError("Beagle bootstrap requires --bootstrap-block in SNPs")
        return block, None

    chrom = []
    seen = set()
    key = None
    start = 0
    first = prev = 0.0
    count = 0
    span = 0.0
    n_int = 0
    split = 3 if block is None else 1

    # Record the completed chromosome segment and its genetic span
    def finish():
        nonlocal span, n_int
        chrom.append((start, count))
        if block is None and prev > first:
            span += prev - first
            n_int += count - start - 1

    with closing(_bimLines(bfile)) as lines:
        for i, line in enumerate(lines, start=1):
            row = line.split(None, split)
            if not row:
                raise ValueError(f"Invalid BIM row {i}")
            curr = row[0]
            if curr != key:
                if curr in seen:
                    raise ValueError("PLINK .bim chromosomes are not contiguous")
                if key is not None:
                    finish()
                seen.add(curr)
                key, start = curr, count
            if block is None:
                if len(row) < 3:
                    raise ValueError(
                        "PLINK .bim lacks genetic-map positions. Use --bootstrap-block"
                    )
                bad = "PLINK .bim has invalid genetic-map positions. Use --bootstrap-block"
                try:
                    cm = float(row[2])
                except ValueError as err:
                    raise ValueError(bad) from err
                if not np.isfinite(cm):
                    raise ValueError(bad)
                if count == start:
                    first = prev = cm
                else:
                    if cm < prev:
                        raise ValueError(
                            "PLINK .bim genetic positions are not sorted. Use --bootstrap-block"
                        )
                    prev = cm
            count += 1
    if key is not None:
        finish()
    if count != M:
        raise ValueError("PLINK .bim marker count does not match the genotype matrix")
    if block is None:
        if not np.isfinite(span) or span <= 0.0 or n_int == 0:
            raise ValueError("PLINK .bim lacks a genetic map. Use --bootstrap-block in SNPs")
        val = 1.0 + defaults.BOOT_BLOCK_CM * n_int / span
        block = M if not np.isfinite(val) or val >= M else max(1, round(val))
    return block, tuple(chrom)


### Stream metadata tokens without copying likelihoods
def _byteFields(line, limit=None):
    n = len(line)
    i = 0
    count = 0
    while i < n:
        while i < n and line[i] in (32, 9, 10, 13):
            i += 1
        if i == n:
            return
        j = i + 1
        while j < n and line[j] not in (32, 9, 10, 13):
            j += 1
        yield line[i:j]
        count += 1
        if count == limit:
            return
        i = j


### Validate one ANGSD Beagle sample header
def _beagleSamples(header, names=False):
    try:
        header.decode()
    except UnicodeDecodeError as err:
        raise ValueError("Invalid text encoding in ANGSD Beagle header") from err
    fields = iter(_byteFields(header))
    try:
        for _ in range(3):
            next(fields)
    except StopIteration as err:
        raise ValueError("Invalid ANGSD Beagle header") from err

    labels = []
    N = 0
    while True:
        try:
            a = next(fields)
        except StopIteration:
            break
        try:
            b, c = next(fields), next(fields)
        except StopIteration as err:
            raise ValueError("Invalid ANGSD Beagle header") from err
        if a != b or a != c:
            raise ValueError("Beagle sample labels must occur in triplets")
        if names:
            labels.append(a.decode())
        N += 1
    if N == 0:
        raise ValueError("Invalid ANGSD Beagle header")
    return labels if names else N


### Describe the Beagle source used to validate a binary cache
def _beagleKey(beagle, mounts=None):
    # Validate cache identity without rereading the compressed source
    key = fileKey(beagle, mounts)
    key["source"] = key.pop("path")
    return {"version": defaults.LIKELIHOOD_CACHE_VERSION, **key}


### Record the cache file identity
def _likelihoodCacheKey(cache, mounts=None):
    return {f"cache_{k}": v for k, v in fileKey(cache, mounts).items() if k != "path"}


### Stage a bucket likelihood cache without mapping the original file
def _localLikelihoods(cache, shape, size, run):
    M, N, _ = shape
    reserve = _inputReserve(M, 12 * N, size, run)
    with _scratchFile(
        size, run, reserve=reserve, prefix=".fastmixture2-input-", buffering=0
    ) as out:
        r = max(1, min(size, defaults.INPUT_COPY_BYTES))
        B = np.empty(r, np.uint8)
        ram = plink._hostRamBytes()
        drop = ram > 0 and size > ram // 2
        dropped = 0
        try:
            src = open(cache, "rb", buffering=4 << 20)
        except OSError:
            return None
        with src:
            for b in range(0, size, r):
                X = B[: min(r, size - b)]
                try:
                    got = src.readinto(X)
                except OSError:
                    return None
                if got != X.nbytes:
                    return None
                if not _writeAll(out, X):
                    raise OSError(f"Incomplete local likelihood copy: {cache}")
                if drop:
                    dropped = _fadviseDrop(out.fileno(), b + X.nbytes, dropped)
            try:
                extra = src.read(1)
            except OSError:
                return None
            if extra:
                return None
        if drop:
            _fadviseDrop(out.fileno(), size, dropped, final=True)
        del B, X
        out.seek(0)
        try:
            version = np.lib.format.read_magic(out)
            if version == (1, 0):
                read = np.lib.format.read_array_header_1_0
            elif version in ((2, 0), (3, 0)):
                # Float32 cache headers contain only ASCII fields
                read = np.lib.format.read_array_header_2_0
            else:
                return None
            dims, order, dt = read(out)
            off = out.tell()
            if dims != shape or order or dt != np.float32 or off + 12 * M * N != size:
                return None
            L = np.memmap(out, mode="r", dtype=dt, offset=off, shape=shape)
        except (EOFError, OSError, OverflowError, TypeError, ValueError):
            return None
    return L


### Validate cached likelihood metadata before opening or adopting it
def _validateLikelihoodCacheMeta(cache, key, mounts=None):
    if cache is None:
        return None
    meta = f"{cache}.json"
    try:
        with open(meta, "r", encoding="utf-8") as src:
            saved = json.load(src)
        if not isinstance(saved, dict):
            return None
        if any(saved.get(name) != value for name, value in key.items()):
            return None
        cache_key = _likelihoodCacheKey(cache, mounts)
        if any(saved.get(name) != value for name, value in cache_key.items()):
            return None
        M, N = int(saved["markers"]), int(saved["samples"])
        _validateDimensions(M, N)
        if cache_key["cache_size"] < 12 * M * N:
            return None
    except (EOFError, KeyError, OSError, OverflowError, TypeError, ValueError):
        return None
    return M, N, cache_key, saved


### Open a valid three-likelihood cache when available
def _openLikelihoodCache(cache, key, run=None, mounts=None):
    info = _validateLikelihoodCacheMeta(cache, key, mounts)
    if info is None:
        return None
    M, N, cache_key, saved = info
    shape = (M, N, 3)
    if _bucketPath(cache, mounts):
        L = _localLikelihoods(cache, shape, cache_key["cache_size"], run)
    else:
        try:
            L = np.load(cache, mmap_mode="r", allow_pickle=False)
        except (EOFError, OSError, OverflowError, TypeError, ValueError):
            return None
    try:
        valid = _likelihoodCacheKey(cache, mounts) == cache_key
    except OSError:
        valid = False
    if not isinstance(L, np.ndarray):
        close = getattr(L, "close", None)
        if close is not None:
            close()
        return None
    if not valid or L.dtype != np.float32 or L.shape != shape or not L.flags.c_contiguous:
        _closeMapped(L)
        return None
    return L, cache_key, saved


### Reuse pooled frequencies from the matching cache generation
def _readFrequencyCache(cache, M, key, mounts, saved):
    pth = f"{cache}.freq.npy"
    try:
        if any(saved.get(name) != val for name, val in key.items()):
            return None
        freq = saved.get("frequencies", {})
        if freq.get("version") != defaults.LIKELIHOOD_FREQUENCY_VERSION:
            return None
        freq_key = _likelihoodCacheKey(pth, mounts)
        if any(freq.get(name) != val for name, val in freq_key.items()):
            return None
        if freq_key["cache_size"] > 4 * M + 4096:
            return None
        f = np.load(pth, allow_pickle=False)
        if not isinstance(f, np.ndarray):
            f.close()
            return None
        if _likelihoodCacheKey(pth, mounts) != freq_key:
            return None
        if f.dtype != np.float32 or f.shape != (M,):
            return None

        # Accept the empty-marker sentinel or frequencies in [0, 1]
        if not np.all(np.isfinite(f)) or np.any((f != -1.0) & ((f < 0.0) | (f > 1.0))):
            return None
        return np.ascontiguousarray(f)
    except (OSError, EOFError, ValueError, TypeError, AttributeError):
        return None


### Write pooled frequencies to a synced temporary sidecar file
def _stageFrequencyFile(pth, f):
    fd, tmp = _tempFile(pth)
    try:
        with _fdopenTemp(fd, tmp, "wb") as out:
            np.save(out, f, allow_pickle=False)
            out.flush()
            _fsyncFd(out.fileno())
    except BaseException:
        _removeFile(tmp)
        raise
    return tmp


### Cache pooled frequencies separately from likelihoods
def _saveFrequencyCache(G, f):
    info = G.get("frequency_cache") if isLikelihood(G) else None
    if info is None or isFoldMasked(G):
        return
    cache, key = info
    pth = f"{cache}.freq.npy"
    tmp = None
    mounts = _mountTable()
    try:
        if _likelihoodCacheKey(cache, mounts) != key:
            return
        with open(f"{cache}.json", encoding="utf-8") as src:
            saved = json.load(src)
        if any(saved.get(name) != val for name, val in key.items()):
            return
        if _readFrequencyCache(cache, f.size, key, mounts, saved) is not None:
            return
        tmp = _stageFrequencyFile(pth, f)
        if _likelihoodCacheKey(cache, mounts) != key:
            return
        os.replace(tmp, pth)
        tmp = None
        if _likelihoodCacheKey(cache, mounts) != key:
            return
        saved["frequencies"] = {
            "version": defaults.LIKELIHOOD_FREQUENCY_VERSION,
            **_likelihoodCacheKey(pth, mounts),
        }
        if "informative" in G:
            saved["informative"] = int(G["informative"])
        _writeLikelihoodMeta(cache, saved, mounts)
    except (OSError, ValueError, TypeError, AttributeError):
        # Frequency reuse is optional even when an existing cache is read-only
        pass
    finally:
        if tmp is not None:
            _removeFile(tmp)


### Atomically save likelihood-cache metadata
def _writeLikelihoodMeta(cache, key, mounts=None):
    meta = f"{cache}.json"
    key = {**_likelihoodCacheKey(cache, mounts), **key}
    fd, tmp = _tempFile(meta)
    try:
        with _fdopenTemp(fd, tmp, "w", encoding="utf-8") as out:
            json.dump(key, out, sort_keys=True)
            out.write("\n")
            out.flush()
            _fsyncFd(out.fileno())
        os.replace(tmp, meta)
    except BaseException:
        _removeFile(tmp)
        raise


### Parse one Beagle marker in counted-allele order
def _beagleVariant(line, i):
    chunk = line[:256]
    if b"\x0b" not in chunk and b"\x0c" not in chunk:
        head = chunk.split(None, 3)
        fields = (
            head
            if len(head) >= 4 or (len(head) == 3 and len(line) <= 256)
            else tuple(_byteFields(line, 3))
        )
    else:
        fields = tuple(_byteFields(line, 3))
    if len(fields) < 3:
        raise ValueError(f"Invalid Beagle marker row {i}")
    return fields[0], fields[2].upper(), fields[1].upper()


### Capture sample labels while validating the header
def _beagleHeader(line, samples, cache_meta=None):
    if samples is None and cache_meta is None:
        return _beagleSamples(line)
    names = _beagleSamples(line, names=True)
    if samples is not None:
        samples[:] = names
    if cache_meta is not None:
        cache_meta.write(("\t".join(names) + "\n").encode())
    return len(names)


### Format and UTF-8 validate one variant row in counted-allele order
def _formatBeagleVariant(line, i):
    row = b"\t".join(_beagleVariant(line, i))
    try:
        row.decode()
    except UnicodeDecodeError as err:
        raise ValueError(f"Invalid text encoding on Beagle marker row {i}") from err
    return row + b"\n"


### Reuse cached Beagle sample and variant metadata when intact
def _readCachedBeagleMeta(cache, key, meta, samples, M, N, mounts, saved):
    pth = f"{cache}.meta"
    try:
        if any(saved.get(name) != val for name, val in key.items()):
            return False
        meta_key = saved.get("metadata")
        if not isinstance(meta_key, dict):
            return False
        cur_key = _likelihoodCacheKey(pth, mounts)
        if any(meta_key.get(name) != val for name, val in cur_key.items()):
            return False
        with open(pth, "rb", buffering=1024 * 1024) as src:
            hdr = src.readline()
            if not hdr:
                return False
            names = hdr.rstrip(b"\r\n").decode().split("\t")
            if len(names) != N or any(not x or any(c in " \t\r\n" for c in x) for x in names):
                return False
            if meta is not None:
                count = 0
                for raw in src:
                    fields = raw.rstrip(b"\r\n").decode().split("\t")
                    if len(fields) != 3 or any(
                        not x or any(c in " \t\r\n" for c in x) for x in fields
                    ):
                        return False
                    meta.write(raw)
                    count += 1
                if count != M:
                    return False
        if _likelihoodCacheKey(pth, mounts) != cur_key:
            return False
        if samples is not None:
            samples[:] = names
        return True
    except (OSError, UnicodeDecodeError, ValueError, TypeError, AttributeError):
        return False


### Snapshot the metadata requested alongside a reused likelihood cache
def _readBeagleMeta(beagle, meta, samples, M, N):
    with _openGzip(beagle) as src:
        if _beagleHeader(src.readline(), samples) != N:
            raise ValueError("Beagle sample count differs from the likelihood cache")
        if meta is not None:
            i = 1
            for i, line in enumerate(src, start=2):
                meta.write(_formatBeagleVariant(line, i))
            if i != M + 1:
                raise ValueError("Beagle marker count differs from the likelihood cache")


### Write one fixed-size NumPy likelihood-cache header
def _writeLikelihoodHeader(out, M, N):
    # Reserve header space for the final marker count
    pre = np.lib.format.magic(2, 0)
    n = defaults.LIKELIHOOD_CACHE_HEADER_BYTES - len(pre) - 4
    hdr = {
        "descr": np.lib.format.dtype_to_descr(np.dtype(np.float32)),
        "fortran_order": False,
        "shape": (M, N, 3),
    }
    dat = repr(hdr).encode("latin1")
    if len(dat) + 1 > n:
        raise ValueError("Likelihood cache dimensions exceed the reserved NumPy header")
    out.seek(0)
    out.write(pre)
    out.write(struct.pack("<I", n))
    out.write(dat)
    out.write(b" " * (n - len(dat) - 1))
    out.write(b"\n")


### Bound both the number of markers and the decompressed text per batch
def _beagleBatches(src, rows, limit=None):
    lines = []
    size = 0
    limit = defaults.LIKELIHOOD_PARSE_BLOCK_BYTES if limit is None else limit
    for line in src:
        lines.append(line)
        size += len(line)
        if len(lines) == rows or size >= limit:
            yield tuple(lines)
            lines.clear()
            size = 0
    if lines:
        yield tuple(lines)


### Read one batch ahead while the current batch is parsed
def _prefetchBeagle(batches, pool):
    job = pool.submit(next, batches, None)
    while (lines := job.result()) is not None:
        job = pool.submit(next, batches, None)
        yield lines


### Parse one Beagle stream into fixed-header binary storage
def _writeBeagleData(beagle, out, meta=None, samples=None, cache_meta=None, info=None, freq=False):
    pool = ThreadPoolExecutor(max_workers=1) if shared.getThreads() > 1 else nullcontext()
    f_parts = [] if freq else None
    with _openGzip(beagle) as src, pool as worker:
        N = _beagleHeader(src.readline(), samples, cache_meta)
        _validateDimensions(1, N)
        workers = max(1, shared.getThreads() - 1)
        cap = defaults.LIKELIHOOD_PARSE_BLOCK_BYTES
        if cap >= (1 << 20) and workers > 1 and 12 * N * workers > cap:
            cap = min(256 << 20, max(cap, 12 * N * workers))
        rows = max(1, min(32_768, cap // (12 * N)))
        text_cap = cap if cap < (1 << 20) else max(cap, min(512 << 20, 3 * cap))
        X = np.empty((rows, N, 3), dtype=np.float32)
        seen = np.zeros(N, dtype=np.uint8)
        _writeLikelihoodHeader(out, 0, N)
        M = 0
        ram = plink._hostRamBytes()
        written = defaults.LIKELIHOOD_CACHE_HEADER_BYTES
        dropped = 0
        batches = _beagleBatches(src, rows, text_cap)
        if worker is not None:
            batches = _prefetchBeagle(batches, worker)
        for lines in batches:
            n = len(lines)
            if n > _KERNEL_DIMENSION_LIMIT - M:
                raise ValueError("Genotype dimensions exceed the signed 32-bit kernel limit")
            bad = shared.parseLikelihoodBatch(X, lines, seen, worker is not None, info=info)
            if bad:
                raise ValueError(f"Invalid Beagle likelihoods on marker row {M + bad + 1}")
            if f_parts is not None:
                f_blk = np.empty(n, dtype=np.float32)
                shared.estimateLikelihoodFreq(X[:n], f_blk, -1, 1, 0, -1.0)
                f_parts.append(f_blk)
            if meta is not None or cache_meta is not None:
                payload = b"".join(
                    _formatBeagleVariant(line, i) for i, line in enumerate(lines, start=M + 2)
                )
                if meta is not None:
                    meta.write(payload)
                if cache_meta is not None:
                    cache_meta.write(payload)
            M += n
            X[:n].tofile(out)
            written += n * N * 12
            if ram > 0 and written > ram // 2:
                dropped = _fadviseDrop(out.fileno(), written, dropped)
            del lines
            if seen is not None and np.all(seen):
                seen = None
        if ram > 0 and written > ram // 2:
            _fadviseDrop(out.fileno(), written, dropped, final=True)
        if M == 0:
            raise ValueError("Beagle input contains no markers")
        if seen is not None:
            raise ValueError("At least one sample has no informative genotype likelihoods")
        _writeLikelihoodHeader(out, M, N)
    if f_parts is None:
        return M, N
    f_all = f_parts[0] if len(f_parts) == 1 else np.concatenate(f_parts)
    return M, N, f_all


### Map the likelihoods already parsed into a local file
def _mapBeagle(out, M, N):
    return np.memmap(
        out,
        mode="r",
        dtype=np.float32,
        offset=defaults.LIKELIHOOD_CACHE_HEADER_BYTES,
        shape=(M, N, 3),
    )


### Parse Beagle input into temporary binary storage
def _temporaryBeagle(beagle, meta=None, run=None, samples=None, info=None, freq=False):
    reserve = getsize(beagle)
    with _scratchFile(None, run, reserve=reserve, prefix=".fastmixture2-gl-", buffering=0) as out:
        res = _writeBeagleData(beagle, out, meta, samples, info=info, freq=freq)
        M, N, f = res if freq else (*res, None)
        L = _mapBeagle(out, M, N)
        if L.nbytes < defaults.MEMMAP_THRESHOLD_BYTES:
            arr = np.array(L, copy=True, order="C")
            _closeMapped(L)
            L = arr
        return (L, M, N, f) if freq else (L, M, N)


### Parse and atomically cache Beagle input in one pass
def _cacheBeagle(
    beagle,
    cache,
    meta=None,
    run=None,
    samples=None,
    mounts=None,
    info=None,
    freq=False,
    src_key=None,
):
    bucket = _bucketPath(cache, mounts)
    tmp = meta_tmp = freq_tmp = L = f = None
    meta_pth = f"{cache}.meta"
    freq_pth = f"{cache}.freq.npy"
    try:
        with ExitStack() as files:
            if bucket:
                out = files.enter_context(
                    _scratchFile(
                        None, run, reserve=getsize(beagle), prefix=".fastmixture2-gl-", buffering=0
                    )
                )
                cmeta = files.enter_context(
                    _scratchFile(None, run, mode="w+b", prefix=".fastmixture2-meta-")
                )
            else:
                fd, tmp = _tempFile(cache)
                out = files.enter_context(_fdopenTemp(fd, tmp, "wb", buffering=0))
                mfd, meta_tmp = _tempFile(meta_pth)
                cmeta = files.enter_context(_fdopenTemp(mfd, meta_tmp, "wb", buffering=1024 * 1024))
            res = _writeBeagleData(
                beagle, out, meta, samples, cache_meta=cmeta, info=info, freq=freq
            )
            M, N, f = res if freq else (*res, None)
            cmeta.flush()
            if bucket:
                L = _mapBeagle(out, M, N)
                out.seek(0)
                tmp = _copyTemp(out, cache)
                ram = plink._hostRamBytes()
                if ram > 0 and L.nbytes > ram // 2:
                    _fadviseDrop(
                        out.fileno(), defaults.LIKELIHOOD_CACHE_HEADER_BYTES + L.nbytes, final=True
                    )
                cmeta.seek(0)
                mfd, meta_tmp = _tempFile(meta_pth)
                with _fdopenTemp(mfd, meta_tmp, "wb") as dst:
                    shutil.copyfileobj(cmeta, dst, length=defaults.INPUT_COPY_BYTES)
                    dst.flush()
                    _fsyncFd(dst.fileno())
            else:
                _fsyncFd(cmeta.fileno())
                _fsyncFd(out.fileno())
        if src_key is not None:
            # Verify the source before clobbering any previously valid cache
            checkKey(
                src_key, _beagleKey(beagle, mounts), "Beagle input changed while reading", beagle
            )
            # Adopt a valid cache published concurrently by a peer job instead of replacing it
            if bucket:
                info_ex = _validateLikelihoodCacheMeta(cache, src_key, mounts)
                if info_ex is not None and (info_ex[0], info_ex[1]) == (M, N):
                    key_ex = info_ex[2]
                    return (L, M, N, key_ex, None, f, None) if freq else (L, M, N, key_ex, None)
            else:
                existing = _openLikelihoodCache(cache, src_key, run, mounts)
                if existing is not None:
                    L_ex, key_ex, _ = existing
                    if L_ex.shape == (M, N, 3):
                        _closeMapped(L)
                        L = L_ex
                        return (L, M, N, key_ex, None, f, None) if freq else (L, M, N, key_ex, None)
                    _closeMapped(L_ex)
        if f is not None:
            freq_tmp = _stageFrequencyFile(freq_pth, f)

        # Remove old metadata before replacing the cache
        _removeFile(f"{cache}.json")
        _removeFile(meta_pth)
        _removeFile(freq_pth)
        os.replace(tmp, cache)
        tmp = None
        os.replace(meta_tmp, meta_pth)
        meta_tmp = None
        freq_key = None
        if freq_tmp is not None:
            os.replace(freq_tmp, freq_pth)
            freq_tmp = None
            freq_key = _likelihoodCacheKey(freq_pth, mounts)
        key = _likelihoodCacheKey(cache, mounts)
        if key["cache_size"] != defaults.LIKELIHOOD_CACHE_HEADER_BYTES + 12 * M * N:
            raise ValueError(f"Invalid likelihood cache: {cache}")
        meta_key = _likelihoodCacheKey(meta_pth, mounts)
        if L is None:
            L = np.load(cache, mmap_mode="r", allow_pickle=False)
            if not isinstance(L, np.ndarray):
                close = getattr(L, "close", None)
                if close is not None:
                    close()
                L = None
                raise ValueError(f"Invalid likelihood cache: {cache}")
            checkKey(
                key,
                _likelihoodCacheKey(cache, mounts),
                "Likelihood cache changed while reading",
                cache,
            )
        return (L, M, N, key, meta_key, f, freq_key) if freq else (L, M, N, key, meta_key)
    except BaseException:
        _closeMapped(L)
        raise
    finally:
        if tmp is not None:
            _removeFile(tmp)
        if meta_tmp is not None:
            _removeFile(meta_tmp)
        if freq_tmp is not None:
            _removeFile(freq_tmp)


### Read one gzipped ANGSD Beagle dataset with an optional cache
def readBeagle(beagle, cache=None, meta=None, run=None, samples=None, freq=False):
    L = None
    try:
        if meta is not None:
            meta.seek(0)
            meta.truncate()

        mounts = _mountTable()
        src_key = _beagleKey(beagle, mounts)
        loaded = _openLikelihoodCache(cache, src_key, run, mounts)
        cached = loaded is not None
        parsed_freq = None
        informative = None
        if cached:
            L, key, saved = loaded
            M, N = L.shape[:2]
            if (meta is not None or samples is not None) and not _readCachedBeagleMeta(
                cache, key, meta, samples, M, N, mounts, saved
            ):
                if meta is not None:
                    meta.seek(0)
                    meta.truncate()
                _readBeagleMeta(beagle, meta, samples, M, N)
            parsed_freq = _readFrequencyCache(cache, M, key, mounts, saved)
            val = saved.get("informative")
            if isinstance(val, int) and not isinstance(val, bool) and N <= val <= M * N:
                informative = float(val)
        elif cache is None:
            info = np.zeros(1, dtype=np.intp)
            res = _temporaryBeagle(beagle, meta, run, samples, info=info, freq=freq)
            L, M, N, parsed_freq = res if freq else (*res, None)
            informative = float(info[0])
        else:
            info = np.zeros(1, dtype=np.intp)
            res = _cacheBeagle(
                beagle, cache, meta, run, samples, mounts, info=info, freq=freq, src_key=src_key
            )
            L, M, N, key, meta_key, parsed_freq, freq_key = res if freq else (*res, None, None)
            informative = float(info[0])
            if meta_key is not None:
                checkKey(
                    key,
                    _likelihoodCacheKey(cache, mounts),
                    "Likelihood cache changed while reading",
                    cache,
                )
                meta_doc = {
                    **src_key,
                    **key,
                    "markers": M,
                    "samples": N,
                    "informative": int(info[0]),
                    "metadata": meta_key,
                }
                if freq_key is not None:
                    meta_doc["frequencies"] = {
                        "version": defaults.LIKELIHOOD_FREQUENCY_VERSION,
                        **freq_key,
                    }
                _writeLikelihoodMeta(cache, meta_doc, mounts)
        if cache is not None:
            checkKey(
                key,
                _likelihoodCacheKey(cache, mounts),
                "Likelihood cache changed while reading",
                cache,
            )

        # Detect replacement during cache validation or parsing
        checkKey(src_key, _beagleKey(beagle, mounts), "Beagle input changed while reading", beagle)
        if meta is not None:
            meta.seek(0)
        L.setflags(write=False)
        G = likelihoodData(L, mapped=isinstance(L, np.memmap), check=False)
        if informative is not None:
            G["informative"] = informative
        if cache is not None:
            G["frequency_cache"] = (cache, key)
            G["cache_key"] = {
                "path": os.path.realpath(cache),
                **{k.removeprefix("cache_"): v for k, v in key.items()},
            }
        bucket = tuple(
            os.path.realpath(p) for p in (beagle, cache) if p is not None and _bucketPath(p, mounts)
        )
        if bucket:
            G["staged"] = bucket
            if cache is not None and os.path.realpath(cache) in bucket:
                if run is not None and (log := run.get("scratch_log", run.get("log"))) is not None:
                    log("Input cache: local float32 likelihoods")
        if parsed_freq is not None:
            G["freq"] = parsed_freq
        q_nrm = np.full(N, 2.0 * M)
        return G, q_nrm, M, N, cached
    except (EOFError, gzip.BadGzipFile, zlib.error) as err:
        _closeMapped(L)
        raise ValueError("Invalid compressed Beagle file") from err
    except BaseException:
        _closeMapped(L)
        raise


### Read the first nonempty row without rewinding the input
def _readTextHeader(src):
    for i, line in enumerate(src, start=1):
        fields = line.split()
        if fields:
            return fields, i, line
    raise ValueError(f"No data found in {src.name}")


### Parse FAM lines into (FID, IID) tuples starting at one 1-based row index
def _parseFamRows(lines, start=1):
    for i, line in enumerate(lines, start=start):
        fields = line.split(None, 2)
        if len(fields) < 2:
            raise ValueError(f"Invalid FAM row {i}")
        yield fields[0], fields[1]


### Parse cached Beagle metadata lines starting at one 1-based row index
def _parseMetaRows(lines, start=1):
    for i, line in enumerate(lines, start=start):
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"Invalid cached Beagle marker row {i}")
        yield tuple(field.decode() for field in fields)


### Stream FID/IID in physical genotype sample order
def sampleRows(bfile=None, beagle=None):
    if (bfile is None) == (beagle is None):
        raise ValueError("Sample metadata require exactly one genotype source")
    if bfile is not None:
        pth = f"{plink.prefixes(bfile)[0]}.fam"
        with open(pth, "r", buffering=1024 * 1024, encoding="utf-8-sig") as src:
            yield from _parseFamRows(src)
        return

    with _openGzip(beagle) as src:
        labels = _beagleSamples(src.readline(), names=True)
    for label in labels:
        yield label, label


### Stream SNP and counted-allele metadata in physical marker order
def variantRows(bfile=None, beagle=None, meta=None):
    if sum(src is not None for src in (bfile, beagle, meta)) != 1:
        raise ValueError("Variant metadata require exactly one genotype source")
    if bfile is not None:
        with closing(_bimLines(bfile)) as lines:
            yield from _parseBimRows(lines)
        return

    if meta is not None:
        meta.seek(0)
        yield from _parseMetaRows(meta)
        return

    with _openGzip(beagle) as src:
        _beagleSamples(src.readline())
        for i, line in enumerate(src, start=2):
            # Beagle counts allele2 while PLINK counts A1
            yield tuple(field.decode() for field in _beagleVariant(line, i))


### Resolve one frequency row against the target counted allele
def _alleleFlip(t_a1, t_a2, p_a1, p_a2):
    t1, t2 = t_a1.upper(), t_a2.upper()
    p1, p2 = p_a1.upper(), p_a2.upper()
    ambig = _BASE_COMPLEMENT.get(t1) == t2
    for a1, a2 in ((p1, p2), (_BASE_COMPLEMENT.get(p1), _BASE_COMPLEMENT.get(p2))):
        if a1 == t1 and a2 == t2:
            return False, ambig
        if a1 == t2 and a2 == t1:
            return True, ambig
    raise ValueError("Alleles do not match")


### Recognize the SNP/A1/A2 projection header
def _isProjectionHeader(header):
    return len(header) >= 3 and tuple(x.upper() for x in header[:3]) == ("SNP", "A1", "A2")


### Read plain or FID/IID-annotated supervision labels
def readSupervision(pth, N, rows=None):
    with open(pth, "r", buffering=1024 * 1024, encoding="utf-8-sig") as src:
        header, skip, _ = _readTextHeader(src)
        info = len(header) >= 2 and tuple(x.upper() for x in header[:2]) == ("FID", "IID")
        if info:
            if len(header) != 3:
                raise ValueError("Annotated supervision requires FID, IID, and POP columns")
            if rows is None:
                raise ValueError("Annotated supervision requires genotype sample metadata")
            y = np.empty(N, dtype=np.int64)
            ref = iter(rows)
            count = 0
            missing = object()
            for i, line in enumerate(src, start=skip + 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 3:
                    raise ValueError(f"Invalid annotated supervision row {i}")
                row = next(ref, missing)
                if row is missing or (fields[0], fields[1]) != row:
                    raise ValueError("FID/IID or sample order differ in supervision file")
                val = int(fields[2])
                if count >= N:
                    raise ValueError("Supervision and genotype samples differ in length")
                try:
                    y[count] = val
                except OverflowError as err:
                    raise ValueError(f"Invalid annotated supervision row {i}") from err
                count += 1
            if count != N or next(ref, missing) is not missing:
                raise ValueError("Supervision and genotype samples differ in length")
            return y, True
        src.seek(0)
        y = np.loadtxt(src, dtype=np.int64, ndmin=2)
    if y.shape != (N, 1):
        raise ValueError("Supervision file does not match the sample count")
    return np.ascontiguousarray(y[:, 0]), False


### Validate and orient annotated frequencies while their text is resident
def _alignProjection(text, P, ref, skip, allow_ambiguous, fast, try_fast=True):
    if fast and try_fast and P.shape[0] > 0:
        batch = list(islice(ref, P.shape[0]))
        if len(batch) == P.shape[0]:
            res = shared.alignProjectionRows(text, batch, P, allow_ambiguous)
            if res is not None:
                return res
        ref = chain(batch, ref)
    count = flips = n_amb = 0
    split = 3 if fast else -1
    width = 4 if fast else P.shape[1] + 3
    for i, line in enumerate(text.split("\n"), start=skip + 1):
        fields = line.split(None, split)
        if not fields:
            continue
        if len(fields) != width:
            raise ValueError(f"Invalid annotated projection row {i}")
        row = next(ref, None)
        if row is None or fields[0] != row[0]:
            raise ValueError("SNP identifiers or variant order differ in projection file")
        if count == P.shape[0]:
            raise ValueError("Projection and genotype variants differ in length")
        try:
            flip, ambig = _alleleFlip(row[1], row[2], fields[1], fields[2])
        except ValueError as err:
            raise ValueError(f"Projection alleles differ at {row[0]}") from err
        if ambig:
            if not allow_ambiguous:
                raise ValueError(
                    f"Strand-ambiguous projection variant {row[0]}. "
                    "Remove it or use --allow-ambiguous"
                )
            n_amb += 1
        if flip:
            P[count] = 1.0 - P[count]
            flips += 1
        count += 1
    if count != P.shape[0]:
        raise ValueError("Projection and genotype variants differ in length")
    return flips, n_amb


### Parse BIM lines into (SNP, A1, A2) tuples starting at one 1-based row index
def _parseBimRows(lines, start=1):
    for i, line in enumerate(lines, start=start):
        fields = line.split()
        if len(fields) < 6:
            raise ValueError(f"Invalid BIM row {i}")
        yield fields[1], fields[4].upper(), fields[5].upper()


### Read plain or SNP/A1/A2-annotated ancestral frequencies
def readProjection(pth, M, K, rows=None, allow_ambiguous=False):
    with open(pth, "r", buffering=1024 * 1024, encoding="utf-8-sig") as src:
        return _readProjection(src, _readTextHeader(src), M, K, rows, allow_ambiguous)


### Fill the fixed P matrix in bounded text blocks
def _readProjection(src, head, M, K, rows, allow_ambiguous, ref_src=None):
    header, skip, line = head
    info = _isProjectionHeader(header)
    if allow_ambiguous and not info:
        raise ValueError("--allow-ambiguous requires an annotated projection file")
    raw_bim = None
    if info:
        if len(header) != K + 3 or len(set(header[3:])) != K:
            raise ValueError(f"Annotated projection requires SNP, A1, A2, and {K} populations")
        if rows is None and (ref_src is None or ref_src.get("bfile") is None):
            raise ValueError("Annotated projection requires genotype variant metadata")
        pops = tuple(header[3:])
        if rows is None:
            raw_bim = _bimLines(ref_src["bfile"])
            ref = None
        else:
            ref = iter(rows)
        line = ""
    else:
        pops = None
    P = np.empty((M, K))
    b = flips = n_amb = 0
    with closing(raw_bim) if raw_bim is not None else nullcontext():
        while text := line + src.read(defaults.PROJECTION_BLOCK_BYTES):
            line = ""
            if not text.endswith("\n"):
                text += src.readline()
            n = shared.projectionBlock(text, P[b:], info)
            fast = n >= 0
            if not fast:
                # Preserve NumPy's accepted formats and FP64 rounding
                try:
                    X = np.loadtxt(
                        StringIO(text),
                        usecols=range(3, K + 3) if info else None,
                        comments=None if info else "#",
                        ndmin=2,
                    )
                except IndexError as err:
                    raise ValueError(f"Projection P matrix must have shape ({M}, {K})") from err
                n = X.shape[0]
                if n and X.shape[1] != K:
                    raise ValueError(f"Projection P matrix must have shape ({M}, {K})")
                if n and not (0.0 <= np.min(X) and np.max(X) <= 1.0):
                    raise ValueError("Projection frequencies must lie between zero and one")
            e = b + n
            if e > M:
                raise ValueError(f"Projection P matrix must have shape ({M}, {K})")
            if not fast and n:
                P[b:e] = X
            if info:
                if fast and n == 0:
                    f = a = 0
                elif raw_bim is not None:
                    chunk = list(islice(raw_bim, n))
                    res = (
                        shared.alignProjectionText(
                            text, "".join(chunk), P[b:e], True, allow_ambiguous
                        )
                        if fast and len(chunk) == n
                        else None
                    )
                    if res is not None:
                        f, a = res
                    else:
                        f, a = _alignProjection(
                            text,
                            P[b:e],
                            _parseBimRows(chunk, start=b + 1),
                            skip,
                            allow_ambiguous,
                            fast,
                            try_fast=False,
                        )
                else:
                    f, a = _alignProjection(text, P[b:e], ref, skip, allow_ambiguous, fast)
                flips += f
                n_amb += a
                skip += text.count("\n")
            b = e
        if b != M:
            raise ValueError(f"Projection P matrix must have shape ({M}, {K})")
        if info:
            extra = next(raw_bim, None) if raw_bim is not None else next(ref, None)
            if extra is not None:
                if raw_bim is not None:
                    next(_parseBimRows((extra,), start=M + 1))
                raise ValueError("Projection and genotype variants differ in length")
    return P, flips if info else None, n_amb if info else None, pops


### Validate and bound pooled frequencies for initialization
def prepareFrequencies(f, strict):
    # Strict fits reject empty or edge markers while masked CV uses safe bounds
    miss = (f == -1.0) | ~np.isfinite(f)
    bad = np.any(miss)
    if strict and bad:
        raise ValueError("Cannot initialize from markers with no observations")
    if bad:
        f[miss] = 0.5
    if strict and (np.min(f) <= 0.0 or np.max(f) >= 1.0):
        raise ValueError("Please perform MAF filtering before running fastmixture2")
    if not strict:
        np.clip(f, 1e-5, 1.0 - 1e-5, out=f)


### Retain raw pooled frequencies before applying initialization bounds
def _retainFrequencies(G, f):
    if (
        isLikelihood(G)
        and not isFoldMasked(G)
        and not G["data"].flags.writeable
        and "freq" not in G
    ):
        G["freq"] = f.copy()
        _saveFrequencyCache(G, f)


### Initialize constrained random P/Q without scanning the data
def initializeRandom(G, K, rng):
    K = defaults.validateK(K)
    M, N, gl = validateStorage(G)
    if K > min(M, N):
        raise ValueError("K exceeds the data matrix dimensions")
    e = 1e-5
    P = rng.random(size=(M, K))
    Q = rng.random(size=(N, K))
    np.clip(P, e, 1.0 - e, out=P)
    np.clip(Q, e, 1.0 - e, out=Q)
    Q /= np.sum(Q, axis=1, keepdims=True)
    if gl and K > 1:
        Q *= 1.0 - K * e
        Q += e
    return P, Q


### Initialize P/Q from pooled frequencies or SVD/ALS and subset refinement
def initializeUnsupervised(G, K, rng, strict=True, run=None, fit=None, limit=None):
    K = defaults.validateK(K)
    M, N, gl = validateStorage(G)
    if K > min(M, N):
        raise ValueError("K exceeds the data matrix dimensions")
    if run is not None:
        run.pop("init", None)
    cache = None if run is None else run.get("init_cache")
    saved_f = None if cache is None else cache.get("freq")
    if saved_f is not None and not kernels.isFoldMasked(G) and "freq" not in G:
        f = np.array(saved_f, dtype=np.float32, order="C", copy=True)
    else:
        f = np.empty(M, dtype=np.float32)
        kernels.estimateFreq(G, f, empty=-1.0)
        _retainFrequencies(G, f)
        if (
            cache is not None
            and cache.get("store", True)
            and isLikelihood(G)
            and not kernels.isFoldMasked(G)
            and "freq" not in cache
        ):
            cache["freq"] = f.copy()
    prepareFrequencies(f, strict)
    if K == 1:
        return np.clip(f[:, None].astype(float), 1e-5, 1.0 - 1e-5), np.ones((N, 1))

    log = None if run is None else run.get("log")
    refine = _subsetMarkers(G, run)
    m = defaults.initializationMarkerCount(M)
    seed = None if run is None else run.get("seed")
    s = initializationMarkers(M, m, rng, seed) if m < M else None
    c = defaults.svdMarkerChunk(N)
    cache = None if run is None else run.get("init_cache")
    opt = {} if cache is None else {"cache": cache}
    U, S, V = randomSVD(G, f, K - 1, m, c, defaults.SVD_POWER_ITERATIONS, rng, s, **opt)
    if s is not None and not refine:
        return factorSubStream(
            G, U, S, V, f, s, c, defaults.ALS_MAX_ITERATIONS, defaults.ALS_TOLERANCE, rng, log=log
        )
    P, Q = factorALS(
        U,
        S,
        V,
        f[s] if s is not None else f,
        defaults.ALS_MAX_ITERATIONS,
        defaults.ALS_TOLERANCE,
        rng,
        gl=gl,
        log=log,
    )
    del U, S, V
    if refine:
        if fit is None:
            from fastmixture2 import functions

            fit = partial(functions.likelihoodRun if gl else functions.sqpRun, subset=True)
        _refineSubset(G, P, Q, s, run, fit, limit, rng=rng)
        P0 = P
        P = _projectP(G, f, Q)
        P[s] = P0
    return P, Q


### Merge nearby frequency columns and split another component
def _mergeSplit(P, Q, rng, i):
    K = Q.shape[1]
    A = P.T @ P
    d = np.diag(A)
    A = d[:, None] + d[None, :] - 2.0 * A
    idx = np.triu_indices(K, 1)
    j = np.argsort(A[idx], kind="stable")[i % K]
    u, v = idx[0][j], idx[1][j]
    w = Q.sum(axis=0)
    z = w.copy()
    z[[u, v]] = -1.0
    c = int(np.argmax(z))
    d = 0.5 * (P[:, u] - P[:, v])
    a, b = w[u], w[v]
    if a + b == 0.0:
        a = b = 1.0
    P[:, u] = (a * P[:, u] + b * P[:, v]) / (a + b)
    np.clip(P[:, u], 1e-5, 1.0 - 1e-5, out=P[:, u])
    Q[:, u] += Q[:, v]
    np.minimum(Q[:, u], 1.0, out=Q[:, u])
    z = rng.uniform(0.25, 0.75, len(Q))
    Q[:, v] = Q[:, c] * z
    Q[:, c] *= 1.0 - z
    np.clip(P[:, c] - d, 1e-5, 1.0 - 1e-5, out=P[:, v])
    np.clip(P[:, c] + d, 1e-5, 1.0 - 1e-5, out=P[:, c])


### Wrap materialized or mapped subset arrays as a genotype dictionary
def _wrapStorage(X, N, gl, mapped):
    if gl:
        return likelihoodData(X, mapped=mapped, check=False)
    return packedGenotypes(X, N, mapped=mapped)


### Gather selected rows within the copy budget
def _subsetData(G, s, limit, order=None, run=None):
    X = G["data"]
    gl = isLikelihood(G)
    N = G["samples"]
    shape, dt, size = plink.layout(X)
    row = size // shape[0]
    sparse = len(s) * 2 <= shape[0]
    shape = (len(s), *shape[1:])
    mapped = len(s) * row > limit
    r = max(1, min(defaults.SVD_CHUNK_MARKERS, limit // row))
    release_in = (
        mapped
        and kernels.isMemoryMapped(G)
        and plink.mappedExceedsRam(X, np=np)
        and len(s) > 0
        and bool(np.all(s[:-1] <= s[1:]))
    )
    nrm = np.zeros(N) if mapped and not gl else None
    tmp = np.empty(N) if nrm is not None else None
    with (
        plink.mappedStream(X, np, random=sparse),
        (
            _scratchFile(len(s) * row, run, prefix=".fastmixture2-init-", buffering=0)
            if mapped
            else nullcontext()
        ) as out,
    ):
        if order is not None:
            idx = np.asarray(order, dtype=np.uint32, order="C")
            s_u32 = np.asarray(s, dtype=np.uint32, order="C")
            B = G["data"] if gl else nativeData(G)
            select = (
                shared.selectLikelihoodSamples
                if gl
                else partial(shared.selectSamples, rows=packedRows(G))
            )
        if mapped:
            ram = plink._hostRamBytes()
            drop = ram > 0 and len(s) * row > ram // 2
            dropped = 0
            buf = np.empty((min(r, len(s)), *shape[1:]), dtype=dt)
            scratch = shared.inspectScratch(N) if nrm is not None else None
            for b in range(0, len(s), r):
                e = min(b + r, len(s))
                x = buf[: e - b]
                if order is not None:
                    select(B, x, s_u32[b:e], idx)
                else:
                    plink.takeRows(X, s[b:e], out=x)
                if nrm is not None:
                    shared.countPackedRows(x, tmp, N, scratch=scratch)
                    nrm += tmp
                x.tofile(out)
                if release_in:
                    plink.mappedRelease(X, int(s[b]), int(s[e - 1]) + 1, np, checked=True)
                if drop:
                    dropped = _fadviseDrop(out.fileno(), e * row, dropped)
            if drop:
                _fadviseDrop(out.fileno(), len(s) * row, dropped, final=True)
            del buf, x
        elif order is not None:
            Y = np.empty(shape, dtype=dt)
            select(B, Y, s_u32, idx)
        else:
            Y = plink.takeRows(X, s)
        if order is not None:
            del idx, s_u32
        X = np.memmap(out, mode="r", dtype=dt, shape=shape) if mapped else Y
    res = _wrapStorage(X, N, gl, mapped)
    if nrm is not None:
        res["nrm"] = nrm
    return res


### Split both sample panels directly within the copy budget
def _sampleData(G, s, idx, rest, limit, run=None):
    gl = isLikelihood(G)
    s = np.asarray(s, dtype=np.uint32, order="C")
    idx = np.asarray(idx, dtype=np.uint32, order="C")
    rest = np.asarray(rest, dtype=np.uint32, order="C")
    a, b = (len(idx), len(rest)) if gl else ((len(idx) + 3) // 4, (len(rest) + 3) // 4)
    m = len(s)
    tail, dt = ((3,), np.float32) if gl else ((), np.uint8)
    row = (12 if gl else 1) * (a + b)
    B = G["data"] if gl else nativeData(G)
    split = (
        shared.splitLikelihoodSamples if gl else partial(shared.splitSamples, rows=packedRows(G))
    )
    mapped = m * row > limit
    r = max(1, min(m, defaults.SVD_CHUNK_MARKERS, limit // row)) if mapped else m
    A, C = np.empty((r, a, *tail), dt), np.empty((r, b, *tail), dt)
    size = m * b * (12 if gl else 1)
    release_in = (
        mapped
        and kernels.isMemoryMapped(G)
        and plink.mappedExceedsRam(G["data"], np=np)
        and m > 0
        and bool(np.all(s[:-1] <= s[1:]))
    )
    nrm_a = np.zeros(len(idx)) if mapped and not gl else None
    nrm_c = np.zeros(len(rest)) if mapped and not gl else None
    tmp_a = np.empty(len(idx)) if nrm_a is not None else None
    tmp_c = np.empty(len(rest)) if nrm_c is not None else None
    with plink.mappedStream(G["data"], np, random=m * 2 <= genotypeShape(G)[0]):
        if mapped:
            ram = plink._hostRamBytes()
            drop = ram > 0 and m * row > ram // 2
            a_row = a * (12 if gl else 1)
            b_row = b * (12 if gl else 1)
            drop_a = drop_b = 0
            with (
                _scratchFile(
                    m * row - size, run, reserve=size, prefix=".fastmixture2-init-", buffering=0
                ) as out,
                _scratchFile(size, run, prefix=".fastmixture2-init-", buffering=0) as other,
            ):
                scratch_a = shared.inspectScratch(len(idx)) if nrm_a is not None else None
                scratch_c = shared.inspectScratch(len(rest)) if nrm_a is not None else None
                for j in range(0, m, r):
                    e = min(j + r, m)
                    x, z = A[: e - j], C[: e - j]
                    split(B, x, z, s[j:e], idx, rest)
                    if nrm_a is not None:
                        shared.countPackedRows(x, tmp_a, len(idx), scratch=scratch_a)
                        shared.countPackedRows(z, tmp_c, len(rest), scratch=scratch_c)
                        nrm_a += tmp_a
                        nrm_c += tmp_c
                    x.tofile(out)
                    z.tofile(other)
                    if release_in:
                        plink.mappedRelease(
                            G["data"], int(s[j]), int(s[e - 1]) + 1, np, checked=True
                        )
                    if drop:
                        drop_a = _fadviseDrop(out.fileno(), e * a_row, drop_a)
                        drop_b = _fadviseDrop(other.fileno(), e * b_row, drop_b)
                if drop:
                    _fadviseDrop(out.fileno(), m * a_row, drop_a, final=True)
                    _fadviseDrop(other.fileno(), m * b_row, drop_b, final=True)
                del A, C, x, z
                A = np.memmap(out, mode="r", dtype=dt, shape=(m, a, *tail))
                C = np.memmap(other, mode="r", dtype=dt, shape=(m, b, *tail))
        else:
            split(B, A, C, s, idx, rest)
    ra, rc = _wrapStorage(A, len(idx), gl, mapped), _wrapStorage(C, len(rest), gl, mapped)
    if nrm_a is not None:
        ra["nrm"] = nrm_a
        rc["nrm"] = nrm_c
    return ra, rc


### Check whether one in-memory batch cache entry fits the shared budget
def _cacheFits(cache, kind, size):
    if cache is None or not cache.get("store", True):
        return False
    cap = defaults.BATCH_CACHE_BYTES
    if size > cap:
        return False
    budget = cache.get("budget")
    if budget is None:
        return True
    peers = cache.get("peers", 1)
    if peers > 1:
        avail = plink.availableHostRamBytes()
        if avail is None:
            avail = plink._hostRamBytes()
        cap = max(cap, min(peers * cap, avail // 16))
    prev = cache.get(f"{kind}_bytes", 0)
    return max(0, budget.get(kind, 0) - prev) + size <= cap


### Record one cached initialization entry against the shared memory budget
def _recordCache(cache, key, val, kind, size):
    cache[key] = val
    budget = cache.get("budget")
    if budget is not None:
        prev = cache.get(f"{kind}_bytes", 0)
        budget[kind] = max(0, budget.get(kind, 0) - prev) + size
        cache[f"{kind}_bytes"] = size


### Check whether a scratch-backed subset panel can stay cached across peers
def _canCacheMappedPanel(cache, size, dirs):
    if cache is None or not cache.get("store", True):
        return False
    if cache.get("peers", 1) <= 1 or not dirs:
        return True
    need = size + (64 << 20) + min(size // 8, 256 << 20)
    avail_ram = None
    for dr, ram_backed in set(dirs):
        try:
            free = shutil.disk_usage(dr).free
        except OSError:
            return False
        if ram_backed:
            if avail_ram is None:
                live = plink.availableHostRamBytes()
                if live is not None:
                    avail_ram = live
                else:
                    cap_ram = plink._hostRamBytes()
                    avail_ram = cap_ram if cap_ram > 0 else -1
            if avail_ram >= 0:
                free = min(free, avail_ram // 2)
        if free < need:
            return False
    return True


### Release cached initialization arrays and reclaim their shared budget
def _releaseInitCache(cache):
    if not cache:
        return
    budget = cache.get("budget")
    if budget is not None:
        for key in ("svd", "panel"):
            used = cache.pop(f"{key}_bytes", 0)
            if used:
                budget[key] = max(0, budget.get(key, 0) - used)
    cache.clear()


### Retain one refined subset panel within the shared cache budget
def _cachePanel(cache, val, panels, dirs):
    if cache is None:
        return
    size = sum(X["data"].nbytes for X in panels)
    mapped = panels[0]["mapped"]
    if _canCacheMappedPanel(cache, size, dirs) if mapped else _cacheFits(cache, "panel", size):
        for X in panels:
            if isLikelihood(X):
                X["data"].setflags(write=False)
        if mapped:
            cache["panel"] = val
        else:
            _recordCache(cache, "panel", val, "panel", size)


### Refine selected individuals and project remaining Q at fixed P
def _refineSamples(G, P, Q, s, fit, sub, limit, rng, cache=None):
    N, m = len(Q), len(s)
    n = defaults.INITIALIZATION_SAMPLES
    panel = None if cache is None else cache.get("panel")
    if panel is None:
        idx = np.sort(rng.choice(N, n, replace=False)).astype(np.uint32)
        mask = np.ones(N, dtype=bool)
        mask[idx] = False
        rest = np.flatnonzero(mask).astype(np.uint32)
        del mask
        X, Z = _sampleData(G, s, idx, rest, limit, run=sub)
        dirs = sub.pop("scratch_dirs", None)
        nrm = np.full(N, 2.0 * m)
        if not isLikelihood(G):
            if "nrm" in X and "nrm" in Z:
                nrm[:n], nrm[n:] = X.pop("nrm"), Z.pop("nrm")
            else:
                shared.countPackedRows(X["data"], nrm[:n], n)
                shared.countPackedRows(Z["data"], nrm[n:], N - n)
            if np.min(nrm) == 0:
                return
        _cachePanel(cache, (X, Z, idx, rest, nrm), (X, Z), dirs)
    else:
        X, Z, idx, rest, nrm = panel
    q = np.ascontiguousarray(Q[idx])
    res = fit(X, P, q, nrm[:n], None, sub)
    Q[idx] = q
    del X, q
    q = np.ascontiguousarray(Q[rest])
    proj = fit(Z, P, q, nrm[n:], None, sub, fixed=True)
    Q[rest] = q
    status = res["status"]
    if status == "subset handoff" or proj["status"] == "numerical failure":
        status = proj["status"]
    return {
        **res,
        "like": res["like"] + proj["like"],
        "elapsed": res["elapsed"] + proj["elapsed"],
        "conv": res["conv"] and proj["conv"],
        "status": status,
        "samples": n,
        "projection": proj,
    }


### Refine subset P/Q with isolated fit settings
def _refineSubset(G, P, Q, s, run, fit, limit=None, order=None, rng=None):
    from fastmixture2.functions import logInfo

    N, m = Q.shape[0], len(s)
    limit = defaults.SVD_WORKSPACE_BYTES if limit is None else limit
    opt = {} if run is None else run
    sub = {
        "iter": opt.get("iter", 1000),
        "tole": opt.get("tole", defaults.OPTIMIZER_TOLERANCE),
        "check": 1,
        "quiet": True,
        "gpu": opt.get("gpu", False),
    }
    if opt.get("subset"):
        sub["subset"] = True
    if "scratch" in opt:
        sub["scratch"] = opt["scratch"]
    if (log := opt.get("scratch_log", opt.get("log"))) is not None:
        sub["scratch_log"] = log
    cache = opt.get("init_cache")
    if order is not None or (cache is not None and not cache.get("keep_panel")):
        cache = None
    if cache is not None and cache.get("store", True) and cache.get("panel") is None:
        sub["scratch_dirs"] = []
    if rng is not None and order is None and N > defaults.INITIALIZATION_SAMPLES:
        if "seed" in opt:
            # Keep sample selection independent of SVD/ALS draws
            rng = np.random.default_rng([opt["seed"], N, 0x53414D50, 0])
        res = _refineSamples(G, P, Q, s, fit, sub, limit, rng, cache)
        if res is None:
            return
    else:
        panel = None if cache is None else cache.get("panel")
        if panel is None:
            X = _subsetData(G, s, limit, order=order, run=sub)
            dirs = sub.pop("scratch_dirs", None)
            nrm = np.full(N, 2.0 * m)
            if not isLikelihood(G):
                if "nrm" in X:
                    nrm = X.pop("nrm")
                else:
                    shared.countPackedRows(X["data"], nrm, N)
                if np.min(nrm) == 0:
                    return
            _cachePanel(cache, (X, nrm), (X,), dirs)
        else:
            X, nrm = panel
        y = None
        dst = Q
        if order is not None:
            Q = np.ascontiguousarray(Q[order])
            if N > 1:
                sub["n_chunk"] = defaults.sqpSampleChunk(N - N // 2, Q.shape[1], mapped=X["mapped"])
                y = Q[N - N // 2 :].copy()
        res = fit(X, P, Q, nrm, y, sub)
        if order is not None:
            dst[order] = Q
        del X
    if run is not None:
        run["init"] = {**res, "markers": m}
        msg = f"{res['iter']} SQP iterations"
        if "projection" in res:
            msg += (
                f" + {res['projection']['iter']} Q iterations | {res['samples']}/{N} joint samples"
            )
        logInfo(
            run, f"Subset refinement: {m} SNPs | {msg} | {res['elapsed']:.1f} s | {res['status']}"
        )
    return res


### Select a proper subset without leaking held-out genotypes
def _subsetMarkers(G, run):
    M, _ = genotypeShape(G)
    m = defaults.initializationMarkerCount(M)
    opt = {} if run is None else run
    if isFoldMasked(G) or m == M or opt.get("iter", 1000) <= 0 or not opt.get("subset_init", True):
        return 0
    return m


### Fit full-marker frequencies at fixed ancestry proportions
def _projectP(G, f, Q):
    if isFoldMasked(G):
        raise ValueError("Full-marker frequency projection does not support fold masks")
    M, N = genotypeShape(G)
    A = np.ascontiguousarray(_projectCoef(Q).T)
    gl = isLikelihood(G)
    r = max(1, min(M, defaults.SVD_CHUNK_MARKERS, defaults.SVD_WORKSPACE_BYTES // (8 * N)))
    work = svd.packedWorkspace(M, N, Q.shape[1], True, 8 * M * N, defaults.SVD_WORKSPACE_BYTES)
    release = kernels.isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)
    if work is not None:
        P = np.empty((M, Q.shape[1]), dtype=np.float64)
        B = None if gl else nativeData(G)
        rows = None if gl else packedRows(G)
        L = G["data"] if gl else None
        step = plink.mappedSlabRows(G["data"], max_rows=defaults.SQP_MARKER_CHUNK) if release else M
        with plink.mappedStream(G["data"], np):
            for b in range(0, M, step):
                e = min(b + step, M)
                p = P[b:e]
                svd.packedProducts(
                    None if B is None else B[b:e],
                    f[b:e],
                    p,
                    A,
                    None,
                    work,
                    2,
                    rows=None if rows is None else rows[b:e],
                    L=None if L is None else L[b:e],
                )
                svd.finishProjectP(p, f[b:e])
                if release:
                    plink.mappedRelease(G["data"], b, e, np, checked=True)
        return P
    X = np.empty((r, N), dtype=np.float64)
    P = np.empty((M, Q.shape[1]), dtype=np.float64)
    B, rows = nativeData(G), packedRows(G)
    with plink.mappedStream(G["data"], np):
        for b in range(0, M, r):
            e = min(b + r, M)
            x = X[: e - b]
            p = P[b:e]
            if gl:
                _centeredChunk(G, x, f, b)
            else:
                svd.plinkChunkPacked64(B, x, f, N, b, rows=rows)
            np.matmul(x, A, out=p)
            svd.finishProjectP(p, f[b:e])
            if release:
                plink.mappedRelease(G["data"], b, e, np, checked=True)
    return P


### Solve fixed-Q projection coefficients with a QR fallback
def _projectCoef(Q):
    Q = np.asarray(Q, dtype=np.float64)
    C = _alsNormal(Q.T @ Q, Q.T)
    if C is None:
        U, R = np.linalg.qr(Q, mode="reduced")
        C = np.linalg.lstsq(R, U.T, rcond=defaults.ALS_RCOND)[0]
    return C


### Draw one marker per ordered stratum
def sampleMarkers(M, B, rng):
    _validateDimensions(M, 1)
    if B < 1:
        raise ValueError("Marker count must be positive")
    if B >= M:
        return np.arange(M, dtype=np.uint32)
    x = np.arange(B + 1, dtype=np.int64) * M // B
    return rng.integers(x[:-1], x[1:]).astype(np.uint32)


### Select the initializer panel without consuming SVD/ALS draws
def initializationMarkers(M, B, rng, seed=None):
    draw = deepcopy(rng) if seed is None else np.random.default_rng([seed, M, B, 0x534E5053])
    return sampleMarkers(M, B, draw)


### Decode and center one SVD marker tile
def _centeredChunk(G, X, f, m, s=None):
    fold, folds, seed = kernels._mask(G)
    if isLikelihood(G):
        if s is None:
            fn = svd.likelihoodChunk64 if X.dtype == np.float64 else svd.likelihoodChunk
            fn(G["data"], X, f, m, fold, folds, seed)
        else:
            svd.likelihoodChunkIndexed(G["data"], X, s, f, m, fold, folds, seed)
        return
    if s is not None:
        svd.plinkChunkPackedIndexed(
            nativeData(G), X, s, f, G["samples"], m, fold, folds, seed, rows=packedRows(G)
        )
        return
    svd.plinkChunkPacked(
        nativeData(G), X, f, G["samples"], m, fold, folds, seed, rows=packedRows(G)
    )


### Atomically replace one text output after a successful write
def _atomicText(pth, write, *args, **kwargs):
    pth = os.path.abspath(pth)
    fd, tmp = _tempFile(pth)
    try:
        with _fdopenTemp(fd, tmp, "w", buffering=8 * 1024 * 1024, encoding="utf-8") as out:
            write(out, *args, **kwargs)
            out.flush()
            _fsyncFd(out.fileno())
        os.replace(tmp, pth)
        tmp = None
    finally:
        if tmp is not None:
            _removeFile(tmp)


### Open one raw FAM, BIM, or cached Beagle metadata stream for annotated writes
@contextmanager
def _rawMetaSource(raw_src):
    kind, target = raw_src
    if kind == "fam":
        pth = f"{plink.prefixes(target)[0]}.fam"
        with open(pth, "r", buffering=1024 * 1024, encoding="utf-8-sig") as src:
            yield src, 0, _parseFamRows, False
        return
    if kind == "bim":
        with closing(_bimLines(target)) as src:
            yield src, 1, _parseBimRows, False
        return
    if kind == "meta":
        target.seek(0)
        yield target, 2, _parseMetaRows, True
        return
    raise ValueError(f"Unknown output metadata source: {kind}")


### Write one matrix with optional streamed row identifiers
def _saveMatrix(pth, X, rows=None, head=None, pops=None, chunk=65_536, raw_src=None, atomic=True):
    if isinstance(chunk, bool) or not isinstance(chunk, Integral) or chunk <= 0:
        raise ValueError("Output chunk size must be positive")
    if rows is not None and raw_src is not None:
        raise ValueError("Specify either rows or raw_src, not both")
    if rows is not None or raw_src is not None:
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("Annotated output matrix must be two-dimensional")
        if rows is not None:
            rows = iter(rows)
        pops = tuple(f"POP{k + 1}" for k in range(X.shape[1])) if pops is None else tuple(pops)
        if len(pops) != X.shape[1] or len(set(pops)) != len(pops):
            raise ValueError("Output population names do not match the matrix columns")
    if atomic:
        _atomicText(pth, _writeMatrix, X, int(chunk), rows, head, pops, raw_src)
        return
    dst = os.path.abspath(pth)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    with open(dst, "w", buffering=8 * 1024 * 1024, encoding="utf-8") as out:
        _writeMatrix(out, X, int(chunk), rows, head, pops, raw_src)
        out.flush()
        _fsyncFd(out.fileno())


### Format matrix text in bounded blocks
def _matrixText(X, sep, chunk):
    fmt = sep.join([defaults.OUTPUT_FORMAT] * X.shape[1]) + "\n"
    n = min(chunk, max(1, 8_192 // max(1, X.shape[1])))
    if (
        shared.FIXED_TEXT
        and defaults.OUTPUT_FORMAT == "%.10f"
        and sep in (" ", "\t")
        and isinstance(X, np.ndarray)
        and X.ndim == 2
        and X.dtype == np.float64
        and X.shape[1]
    ):
        step = min(chunk, max(1, (4 << 20) // (13 * X.shape[1])))
        for b in range(0, X.shape[0], step):
            x = X[b : b + step]
            text = shared.fixedText(np.ascontiguousarray(x), sep == "\t")
            if text is not None:
                yield text
            else:
                for c in range(0, len(x), n):
                    z = x[c : c + n]
                    yield (fmt * len(z)) % tuple(z.flat)
        return
    for b in range(0, X.shape[0], n):
        x = X[b : b + n]
        yield (fmt * len(x)) % tuple(x.flat)


### Write identifier-annotated matrix blocks from parsed row tuples
def _writeAnnotatedRows(out, X, rows, head, chunk):
    miss = object()
    for text in _matrixText(X, "\t", chunk):
        buf = []
        for line in text.splitlines(keepends=True):
            row = next(rows, miss)
            if row is miss or len(row) != len(head):
                raise ValueError("Output metadata do not match the matrix rows")
            buf.append("\t".join(row) + "\t" + line)
        out.writelines(buf)
    if next(rows, miss) is not miss:
        raise ValueError("Output metadata do not match the matrix rows")


### Stream a plain or identifier-annotated matrix in bounded blocks
def _writeMatrix(out, X, chunk, rows=None, head=None, pops=None, raw_src=None):
    if raw_src is not None:
        out.write("\t".join((*head, *pops)) + "\n")
        with _rawMetaSource(raw_src) as (src, mode, parse, binary):
            expected = ("FID", "IID") if mode == 0 else ("SNP", "A1", "A2")
            can_fast = (
                shared.FIXED_TEXT
                and defaults.OUTPUT_FORMAT == "%.10f"
                and isinstance(X, np.ndarray)
                and X.ndim == 2
                and X.dtype == np.float64
                and X.shape[1] > 0
                and tuple(head) == expected
            )
            if not can_fast:
                _writeAnnotatedRows(out, X, parse(src), head, chunk)
                return
            raw_iter = iter(src)
            step = min(chunk, max(1, (4 << 20) // (13 * X.shape[1])))
            for b in range(0, X.shape[0], step):
                x = X[b : b + step]
                n = len(x)
                lines = list(islice(raw_iter, n))
                text = None
                if len(lines) == n:
                    if binary:
                        try:
                            raw_text = b"".join(lines).decode("ascii")
                        except UnicodeDecodeError:
                            raw_text = None
                    else:
                        raw_text = "".join(lines)
                    if raw_text is not None:
                        text = shared.fixedAnnotatedText(raw_text, np.ascontiguousarray(x), mode)
                if text is not None:
                    out.write(text)
                else:
                    _writeAnnotatedRows(out, x, parse(lines, start=b + 1), head, chunk)
            extra = next(raw_iter, None)
            if extra is not None:
                next(parse((extra,), start=X.shape[0] + 1))
                raise ValueError("Output metadata do not match the matrix rows")
        return
    if rows is not None:
        out.write("\t".join((*head, *pops)) + "\n")
        _writeAnnotatedRows(out, X, rows, head, chunk)
        return
    X = np.asarray(X)
    if X.ndim == 2 and not np.iscomplexobj(X):
        out.writelines(_matrixText(X, " ", chunk))
        return
    for b in range(0, X.shape[0], chunk):
        np.savetxt(out, X[b : b + chunk], fmt=defaults.OUTPUT_FORMAT)


### Write Q with optional FID/IID columns
def saveQ(pth, Q, rows=None, pops=None, chunk=65_536, raw_src=None, atomic=True):
    _saveMatrix(pth, Q, rows, ("FID", "IID"), pops, chunk, raw_src=raw_src, atomic=atomic)


### Write P with optional SNP/allele columns
def saveP(pth, P, rows=None, pops=None, chunk=65_536, raw_src=None, atomic=True):
    _saveMatrix(pth, P, rows, ("SNP", "A1", "A2"), pops, chunk, raw_src=raw_src, atomic=atomic)


### Compute a thin SVD through its float64 Gram matrix
def eigSVD(C, K=None):
    if isinstance(C, np.ndarray) and C.ndim == 2 and C.dtype in (np.float32, np.float64):
        gram = svd.gram64(np.ascontiguousarray(C))
    else:
        gram = np.dot(C.T, C)
    D, V = np.linalg.eigh(gram)
    s = slice(None, None, -1) if K is None else slice(None, -(K + 1), -1)
    S = np.sqrt(np.maximum(D[s], 0.0))
    tole = np.sqrt(np.finfo(S.dtype).eps * max(C.shape)) * S[0] if S.size and S[0] > 0.0 else 0.0
    if not S.size or not (S[0] > 0.0) or not (S[-1] > tole):
        # Fall back when the Gram route cannot recover numerical rank
        U, S, V = np.linalg.svd(C, full_matrices=False)
        n = S.shape[0] if K is None else K
        if K is not None and (
            n > S.shape[0]
            or not (S[0] > 0.0)
            or not (S[n - 1] > np.finfo(S.dtype).eps * max(C.shape) * S[0])
        ):
            raise ValueError("Initialization matrix is rank deficient for the selected K")
        return (
            np.ascontiguousarray(U[:, :n]),
            np.ascontiguousarray(S[:n]),
            np.ascontiguousarray(V[:n].T),
        )
    V = V[:, s]
    scale = (V * (1.0 / S)).astype(C.dtype, copy=False)
    U = np.dot(C, scale)
    return (
        np.ascontiguousarray(U, dtype=C.dtype),
        np.ascontiguousarray(S, dtype=C.dtype),
        np.ascontiguousarray(V, dtype=C.dtype),
    )


### Choose the SVD search width from cached sketches or available budget
def _svdWidth(M, N, K, cache):
    L = defaults.svdWidth(M, N, K)
    if cache is None:
        return L, None
    rank = max(K, cache.get("svd_rank", K))
    L_max = defaults.svdWidth(M, N, rank)
    saved = cache.get("svd")
    if saved is not None and (saved[0] == L_max or saved[0] == L):
        return saved[0], saved
    if L_max > L and _cacheFits(cache, "svd", 4 * (M + N) * L_max):
        return L_max, None
    return L, None


### Compute a bounded randomized SVD of centered genotypes
def randomSVD(G, f, K, M, chunk, power, rng, s=None, cache=None):
    N = genotypeShape(G)[1]
    L, saved = _svdWidth(M, N, K, cache)
    if saved is not None:
        _, A, Q, state = saved
        rng.bit_generator.state = state
    else:
        A, Q = _svdSketch(G, f, M, N, L, chunk, power, rng, s)
        size = A.nbytes + Q.nbytes
        if _cacheFits(cache, "svd", size):
            _recordCache(cache, "svd", (L, A, Q, rng.bit_generator.state), "svd", size)
    U, S, V = eigSVD(A, K)
    return U, S, np.ascontiguousarray(np.dot(Q, V))


### Iterate the common randomized basis before extracting a rank
def _svdSketch(G, f, M, N, L, chunk, power, rng, s):
    W = (M + chunk - 1) // chunk
    a = 0.0
    H = np.zeros((N, L), dtype=np.float32)
    Ht = np.empty_like(H)

    # Retain dense centered rows only while they fit comfortably in cache or workspace
    gl = isLikelihood(G)
    dense_lim = (
        defaults.SVD_WORKSPACE_BYTES
        if gl or isFoldMasked(G)
        else min(defaults.SVD_WORKSPACE_BYTES, 32 << 20)
    )
    r = M if 4 * (M * N + L * (M + 3 * N)) <= dense_lim else min(chunk, M)
    work = None
    if r < M and not isFoldMasked(G):
        work = svd.packedWorkspace(M, N, L, False, 4 * r * N, defaults.SVD_WORKSPACE_BYTES, True)
    X = None
    if work is None:
        try:
            X = np.empty((r, N), dtype=np.float32)
        except MemoryError:
            if r <= chunk:
                raise
            r = min(chunk, M)
            X = np.empty((r, N), dtype=np.float32)
    cached = r == M
    A = rng.standard_normal(size=(M, L), dtype=np.float32)
    B = None if gl else nativeData(G)
    rows = None if gl else packedRows(G)
    gl_data = G["data"] if gl else None
    f_sub = f
    s_use = s
    release = s is None and kernels.isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)
    sparse = s is not None and len(s) * 2 <= genotypeShape(G)[0]
    if (
        work is not None
        and s is not None
        and not gl
        and kernels.isMemoryMapped(G)
        and plink.mappedExceedsRam(G["data"], np=np)
        and M * ((N + 3) // 4) <= defaults.SVD_WORKSPACE_BYTES - work.nbytes
    ):
        # Compact scattered mapped rows once so all power iterations stream sequentially
        try:
            f_tmp = np.ascontiguousarray(f[s])
            B_sub = np.empty((M, (N + 3) // 4), dtype=np.uint8)
            with plink.mappedStream(G["data"], np, random=sparse):
                plink.takeRows(G["data"], s, out=B_sub)
            B, rows, f_sub, s_use = B_sub, None, f_tmp, None
        except MemoryError:
            pass

    # Execute one randomized SVD sweep across all markers
    direct = work is not None and work.shape[1] < min(M, 64) * (min(N, 512) + L) + N * L

    def runPass(mode, rhs, out=None, tmp=None):
        if work is not None:
            keep_a = mode != 1 or direct
            if release:
                step = plink.mappedSlabRows(G["data"], max_rows=max(chunk, 65_536))
                for b in range(0, M, step):
                    e = min(b + step, M)
                    if mode < 2:
                        tmp.fill(0.0)
                    svd.packedProducts(
                        None if B is None else B[b:e],
                        f[b:e],
                        A[b:e] if keep_a else None,
                        rhs,
                        tmp if mode < 2 else None,
                        work,
                        mode,
                        idx=None,
                        rows=None if rows is None else rows[b:e],
                        L=None if gl_data is None else gl_data[b:e],
                    )
                    if mode < 2:
                        out += tmp
                    plink.mappedRelease(G["data"], b, e, np, checked=True)
                return
            svd.packedProducts(
                B,
                f_sub,
                A if keep_a else None,
                rhs,
                out,
                work,
                mode,
                idx=s_use,
                rows=rows,
                L=gl_data,
            )
            return
        for w in range(W):
            m = w * chunk
            n = min(chunk, M - m)
            Xw = X[m : m + n] if cached else X[:n]
            Aw = A[m : m + n]
            if mode == 0 or not cached:
                _centeredChunk(G, Xw, f, m, s)
            if mode >= 1:
                np.dot(Xw, rhs, out=Aw)
            if mode <= 1:
                np.dot(Xw.T, Aw, out=tmp)
                out += tmp
            if release and not cached:
                plink.mappedRelease(G["data"], m, m + n, np, checked=True)

    # Prime the randomized range finder
    stream = (
        nullcontext()
        if s is not None and s_use is None
        else plink.mappedStream(G["data"], np, random=sparse)
    )
    with stream:
        runPass(0, H, H, Ht)
        Q, _, _ = eigSVD(H)
        H.fill(0.0)

        # Refine the sample-space basis with dynamic shifts
        for _ in range(power):
            runPass(1, Q, H, Ht)
            if a:
                np.multiply(Q, a, out=Ht)
                H -= Ht
            Q, S, _ = eigSVD(H)
            H.fill(0.0)
            if S[-1] > a:
                a = 0.5 * (S[-1] + a)
        del H, Ht

        # Extract the requested singular vectors
        runPass(2, Q)
    return A, Q


### Construct augmented ALS marker and sample factors
def _alsFactors(U, S, V, f):
    K = U.shape[1]
    X = np.empty((U.shape[0], K + 1), dtype=U.dtype)
    np.multiply(U, 0.5 * S, out=X[:, :K])
    X[:, K] = f
    W = np.empty((V.shape[0], V.shape[1] + 1), dtype=V.dtype)
    W[:, :-1] = V
    W[:, -1] = 1.0
    return X, W


### Promote an ALS tile before multiplication
def _alsBlock(X, b, e):
    if callable(X):
        return np.asarray(X(b, e), dtype=np.float64)
    if isinstance(X, tuple):
        U, S, f = X
        out = np.empty((e - b, U.shape[1] + 1), dtype=np.float64)
        np.multiply(U[b:e], S, out=out[:, :-1], dtype=np.float64)
        out[:, -1] = f[b:e]
        return out
    if X.dtype == np.float64:
        return X[b:e]
    return np.asarray(X[b:e], dtype=np.float64)


### Solve the Gram system or request QR for poor conditioning
def _alsNormal(gram, rhs):
    s = np.linalg.eigvalsh(gram)
    if s[-1] <= 0.0 or s[0] <= s[-1] / defaults.ALS_GRAM_CONDITION_LIMIT:
        return None
    try:
        C = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return None
    return C if np.all(np.isfinite(C)) else None


### Reduce least squares by QR without squaring the condition number
def _alsQR(A, B, chunk):
    R = Y = None
    for b in range(0, A.shape[0], chunk):
        e = min(b + chunk, A.shape[0])
        a, y = _alsBlock(A, b, e), _alsBlock(B, b, e)
        if R is not None:
            a, y = np.vstack((R, a)), np.vstack((Y, y))
        q, R = np.linalg.qr(a, mode="reduced")
        Y = q.T @ y
    return np.linalg.lstsq(R, Y, rcond=defaults.ALS_RCOND)[0]


### Solve normal equations with QR fallback into contiguous float64 coefficients
def _alsSolve(AA, AB, A, B, chunk):
    C = _alsNormal(AA, AB)
    return np.ascontiguousarray(_alsQR(A, B, chunk) if C is None else C, dtype=np.float64)


### Fit ALS coefficients with float64 contractions
def _alsRegression(A, B, chunk=defaults.ALS_BLOCK_ROWS):
    if (
        isinstance(A, np.ndarray)
        and isinstance(B, np.ndarray)
        and A.flags.c_contiguous
        and B.flags.c_contiguous
        and A.dtype in (np.float32, np.float64)
        and B.dtype in (np.float32, np.float64)
    ):
        AA, AB = svd.alsGram(A, B)
    else:
        AA = np.zeros((A.shape[1], A.shape[1]), dtype=np.float64)
        AB = None
        for b in range(0, A.shape[0], chunk):
            e = min(b + chunk, A.shape[0])
            a, x = _alsBlock(A, b, e), _alsBlock(B, b, e)
            if AB is None:
                AB = np.zeros((a.shape[1], x.shape[1]), dtype=np.float64)
            AA += a.T @ a
            AB += a.T @ x
    return _alsSolve(AA, AB, A, B, chunk)


### Apply ALS coefficients into float32 storage
def _alsApply(X, C, chunk=defaults.ALS_BLOCK_ROWS):
    rows = X[0].shape[0] if isinstance(X, tuple) else X.shape[0]
    out = np.empty((rows, C.shape[1]), dtype=np.float32)
    for b in range(0, rows, chunk):
        e = min(b + chunk, rows)
        out[b:e] = _alsBlock(X, b, e) @ C
    return out


### Fit and project one ALS parameter matrix
def _alsStep(A, X, B, project):
    out = _alsApply(X, _alsRegression(A, B).T)
    project(out)
    return out


### Convert ALS estimates to constrained float64 arrays
def _finishALS(P, Q, gl=False):
    e = 1e-5
    P = P.astype(float)
    Q = Q.astype(float)
    np.clip(P, e, 1.0 - e, out=P)
    if gl:
        np.maximum(Q, e, out=Q)
        Q -= e
        Q *= (1.0 - Q.shape[1] * e) / np.sum(Q, axis=1, keepdims=True)
        Q += e
        return P, Q
    np.clip(Q, e, 1.0 - e, out=Q)
    Q /= Q.sum(axis=1, keepdims=True)
    return P, Q


### Alternate the two augmented least-squares maps
def _factorALS(X, W, iter, tole, rng, log=None):
    # Reuse float64 factors across sweeps within the memory limit
    if X.size + W.size <= defaults.ALS_CACHE_BYTES // 8:
        try:
            X, W = X.astype(np.float64, copy=False), W.astype(np.float64, copy=False)
        except MemoryError:
            pass
    X = np.ascontiguousarray(X)
    W = np.ascontiguousarray(W)
    chunk = defaults.ALS_BLOCK_ROWS
    P = rng.random(size=X.shape, dtype=np.float32)
    np.clip(P, 1e-5, 1.0 - 1e-5, out=P)
    Q = np.empty(W.shape, dtype=np.float32)
    Q0 = np.empty_like(Q)

    n = 0
    with kernels.serialBlas(sqp.blasPool()):
        AA, AB = svd.alsGram(P, X)
        C = _alsSolve(AA, AB, P, X, chunk)
        AA, AB, _ = svd.alsUpdate(W, C, Q, None, True, iter > 0)
        for n in range(1, iter + 1):
            C = _alsSolve(AA, AB, Q, W, chunk)
            AA, AB, _ = svd.alsUpdate(X, C, P, None, False, True)
            C = _alsSolve(AA, AB, P, X, chunk)
            Q0, Q = Q, Q0
            AA, AB, rmse = svd.alsUpdate(W, C, Q, Q0, True, n < iter)

            if rmse < tole:
                break
    if log is not None:
        log(f"ALS iterations: {n}")
    return P, Q


### Factor one randomized SVD into ancestry parameters
def factorALS(U, S, V, f, iter, tole, rng, gl=False, log=None):
    X, W = _alsFactors(U, S, V, f)
    P, Q = _factorALS(X, W, iter, tole, rng, log=log)
    del X, W
    return _finishALS(P, Q, gl)


### Fit the SVD subset before one order-preserving full ALS sweep
def factorSub(U0, U, S, V, f, s, iter, tole, rng, gl=False, log=None):
    X, W = _alsFactors(U0, S, V, f[s])
    P0, Q = _factorALS(X, W, iter, tole, rng, log=log)
    del X, P0

    X = (U, 0.5 * S.astype(np.float64), f)
    P = _alsStep(Q, X, W, svd.projectP)
    Q = _alsStep(P, W, X, svd.projectQ)
    del X, W
    return _finishALS(P, Q, gl)


### Stream the full-marker SVD projection into one final ALS sweep
def factorSubStream(G, U, S, V, f, s, chunk, iter, tole, rng, log=None):
    gl = isLikelihood(G)
    M, N = genotypeShape(G)
    r = U.shape[1]
    X0, W = _alsFactors(U, S, V, f[s])
    P0, Q = _factorALS(X0, W, iter, tole, rng, log=log)
    del X0, P0

    Cp = _alsRegression(Q, W)
    Z = np.ascontiguousarray(V * (1.0 / S))
    D = 0.5 * S.astype(np.float64)
    T = np.empty((min(chunk, M), N), dtype=np.float32)
    H = np.empty((min(chunk, M), r), dtype=np.float32)

    release = kernels.isMemoryMapped(G) and plink.mappedExceedsRam(G["data"], np=np)

    # Regenerate augmented tiles for the QR fallback
    def projected(b, e):
        X, U1 = T[: e - b], H[: e - b]
        _centeredChunk(G, X, f, b)
        if release:
            plink.mappedRelease(G["data"], b, e, np, checked=True)
        np.dot(X, Z, out=U1)
        lo, hi = np.searchsorted(s, (b, e), side="left")
        U1[s[lo:hi] - b] = U[lo:hi]
        return _alsBlock((U1, D, f[b:e]), 0, e - b)

    P = np.empty((M, Q.shape[1]), dtype=np.float32)
    PP = np.zeros((Q.shape[1], Q.shape[1]), dtype=np.float64)
    PX = np.zeros((Q.shape[1], r + 1), dtype=np.float64)
    with plink.mappedStream(G["data"], np):
        for b in range(0, M, chunk):
            e = min(b + chunk, M)
            X = projected(b, e)
            aa, ab, _ = svd.alsUpdate(X, Cp, P[b:e], None, False, True)
            PP += aa
            PX += ab
        C = _alsSolve(PP, PX, P, projected, chunk)
    del projected
    T = H = Z = None
    Q = _alsApply(W, C.T)
    svd.projectQ(Q)
    del W
    return _finishALS(P, Q, gl)
