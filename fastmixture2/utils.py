"""Genomic input and randomized-SVD/ALS initialization."""

__author__ = "Jonas Meisner"

import gzip
import json
import os
import shutil
import struct
import tempfile
import uuid
import zlib
from contextlib import suppress
from copy import deepcopy
from functools import partial
from itertools import zip_longest
from os.path import getsize

import numpy as np

from fastmixture2 import defaults, plink, shared, svd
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
)


### Identify the filesystem containing one scratch candidate on Linux
def _scratchKind(dr):
    kind, length = "", -1
    try:
        with open("/proc/self/mountinfo") as src:
            for line in src:
                info, sep, fs = line.partition(" - ")
                if not sep:
                    continue
                mount = info.split()[4]
                for code, val in (
                    (r"\040", " "),
                    (r"\011", "\t"),
                    (r"\012", "\n"),
                    (r"\134", "\\"),
                ):
                    mount = mount.replace(code, val)
                if (dr == mount or dr.startswith(mount.rstrip("/") + "/")) and len(mount) > length:
                    kind, length = " ".join(fs.split()[:2]).lower(), len(mount)
    except OSError:
        pass
    return kind


### Identify bucket-backed paths before mapping their contents
def _bucketPath(pth):
    kind = _scratchKind(os.path.realpath(pth))
    return any(name in kind for name in _BUCKET_FS)


### Describe local files strictly and bucket objects by size and modification time
def fileKey(pth):
    st = os.stat(pth)
    key = {"path": os.path.realpath(pth), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if not _bucketPath(pth):
        key.update(device=st.st_dev, inode=st.st_ino, ctime_ns=st.st_ctime_ns)
    return key


### Report the first changed field in a captured file identity
def checkKey(old, new, message, pth):
    for name, val in old.items():
        if new.get(name) != val:
            raise ValueError(f"{message}: {pth} ({name}: {val!r} -> {new.get(name)!r})")


### Check files still used by the analysis without reading their contents
def checkFiles(files, message):
    for pth, key in files:
        try:
            cur = fileKey(pth)
        except OSError as err:
            raise ValueError(f"{message}: {pth} (unavailable: {err.strerror or err})") from err
        checkKey(key, cur, message, pth)


### Select scratch storage and check available space
def _scratch(create, size, run, reserve=0, **kw):
    opt = {} if run is None else run
    dirs = (
        os.environ.get("TMPDIR"),
        os.environ.get("SLURM_TMPDIR"),
        opt.get("scratch"),
        os.getcwd,
        tempfile.gettempdir,
        "/tmp",
        "/var/tmp",
        partial(os.path.expanduser, "~"),
    )
    seen, errors = set(), []
    need = (0 if size is None else size) + reserve + (64 << 20)
    for entry in dirs:
        if not entry:
            continue
        name = getattr(entry, "__name__", "home") if callable(entry) else os.fspath(entry)
        try:
            dr = os.path.realpath(entry() if callable(entry) else entry)
            name = dr
            if dr in seen:
                continue
            seen.add(dr)
            kind = _scratchKind(dr)
            if any(x in kind for x in _BUCKET_FS):
                errors.append(f"{dr} (bucket mount)")
                continue
            if kind.split(" ", 1)[0] in ("tmpfs", "ramfs") and (size is None or size > 64 << 20):
                errors.append(f"{dr} (RAM-backed storage)")
                continue
            if shutil.disk_usage(dr).free < need:
                errors.append(f"{dr} (insufficient space)")
                continue
            out = create(dir=dr, **kw)
        except OSError as err:
            errors.append(f"{name} ({err.strerror or err})")
            continue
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
        return out
    space = "" if size is None else f" for {need / (1 << 30):.2f} GiB"
    raise OSError(f"No usable scratch storage{space}. Tried: " + " | ".join(errors))


def _scratchFile(size=0, run=None, reserve=0, **kw):
    return _scratch(tempfile.TemporaryFile, size, run, reserve, **kw)


def _scratchDir():
    return _scratch(tempfile.TemporaryDirectory, None, None, prefix=".fastmixture2-output-")


### Reserve a temporary file with standard permissions beside its target
def _tempFile(pth, suffix=".tmp"):
    pth = os.path.abspath(pth)
    dr = os.path.dirname(pth)
    os.makedirs(dr, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_BINARY", 0)
    while True:
        tmp = os.path.join(dr, f".{os.path.basename(pth)}.{uuid.uuid4().hex}{suffix}")
        try:
            return os.open(tmp, flags, 0o666), tmp
        except FileExistsError:
            continue


### Check native and CUDA dimension limits
def _validateDimensions(M, N):
    if M <= 0 or N <= 0:
        raise ValueError("Genotype dimensions must be positive")
    if M > _KERNEL_DIMENSION_LIMIT or N > _KERNEL_DIMENSION_LIMIT:
        raise ValueError("Genotype dimensions exceed the signed 32-bit kernel limit")


### Count and validate one PLINK metadata table
def _plinkRowCount(pth, fields, name):
    state = np.zeros(3, dtype=np.intp)
    last = "\n"
    try:
        with open(pth, "r", buffering=1024 * 1024) as src:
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


### Verify identical sample IDs and order without retaining FAM tables
def _sameSamples(a, b):
    # Skip reparsing identical copies of the validated FAM
    with open(a, "rb") as ref, open(b, "rb") as src:
        while block := ref.read(1 << 20):
            if block != src.read(len(block)):
                break
        else:
            if not src.read(1):
                return
    with open(a) as ref, open(b) as src:
        for i, (x, y) in enumerate(zip_longest(ref, src), start=1):
            if x is None or y is None:
                raise ValueError(f"PLINK sample counts differ in {b}")
            x, y = x.split(), y.split()
            if len(y) != 6:
                raise ValueError(f"Invalid FAM row {i} in {b}")
            if x[:2] != y[:2]:
                raise ValueError(f"PLINK sample IDs or order differ in {b} at row {i}")


### Read ordered packed inputs with automatic bucket staging
def readPlink(bfile, run=None):
    pfx = plink.prefixes(bfile)
    fam = f"{pfx[0]}.fam"
    N = _plinkRowCount(fam, 6, "FAM")
    if N == 0:
        raise ValueError("PLINK .fam file contains no samples")
    L = (N + 3) // 4
    sizes, seen, M = [], set(), 0
    for i, name in enumerate(pfx):
        if i:
            _sameSamples(fam, f"{name}.fam")
        bed = f"{name}.bed"
        with open(bed, "rb") as src:
            if src.read(3) != b"\x6c\x1b\x01":
                raise ValueError("Invalid SNP-major PLINK .bed file")
        size = getsize(bed) - 3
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
            st = os.stat(bed)
            key = st.st_dev, st.st_ino
            if key in seen:
                raise ValueError("PLINK BED inputs must be distinct files")
            seen.add(key)
        sizes.append(size)
    mapped = len(pfx) > 1 or sizes[0] >= defaults.MEMMAP_THRESHOLD_BYTES
    bucket = tuple(os.path.realpath(f"{p}.bed") for p in pfx if _bucketPath(f"{p}.bed"))
    keys = [(pth, fileKey(pth)) for pth in bucket]
    if mapped and bucket:
        G, q_nrm, M, N = _localPlink(pfx, sizes, N, run)
    else:
        parts = []
        for name, size in zip(pfx, sizes, strict=True):
            bed = f"{name}.bed"
            if mapped:
                B = np.memmap(bed, mode="r", dtype=np.uint8, offset=3, shape=(size // L, L))
            else:
                with open(bed, "rb") as src:
                    src.seek(3)
                    B = np.fromfile(src, dtype=np.uint8).reshape(size // L, L)
            parts.append(B)
        B = parts[0] if len(parts) == 1 else plink.packedFiles(parts)
        del parts
        G = packedGenotypes(B, N, mapped=mapped)
        del B
        q_nrm = np.empty(N)
        f = np.empty(M, dtype=np.float32)
        shared.inspectPackedRows(nativeData(G), f, q_nrm, N, -1.0, rows=packedRows(G))
        G["freq"] = f
    if bucket:
        checkFiles(keys, "PLINK input changed while reading")
        G["staged"] = bucket
    return G, q_nrm, M, N


### Stage bucket-backed packed rows once for every analysis mode
def _localPlink(pfx, sizes, N, run):
    L = (N + 3) // 4
    size = sum(sizes)
    M = size // L
    m = defaults.initializationMarkerCount(M)
    reserve = (m * L if m < M else 0) + min(size, 1 << 30)
    with _scratchFile(
        size, run, reserve=reserve, prefix=".fastmixture2-input-", buffering=0
    ) as out:
        r = min(M, max(1, defaults.INPUT_COPY_BYTES // L))
        B = np.empty((r, L), np.uint8)
        f, nrm, tmp = np.empty(M, np.float32), np.zeros(N), np.empty(N)
        b = 0
        for name, n in zip(pfx, sizes, strict=True):
            with open(f"{name}.bed", "rb") as src:
                if src.read(3) != b"\x6c\x1b\x01":
                    raise ValueError("Invalid SNP-major PLINK .bed file")
                for j in range(0, n // L, r):
                    m = min(r, n // L - j)
                    X = B[:m]
                    if src.readinto(X) != X.nbytes or out.write(X) != X.nbytes:
                        raise OSError(f"Incomplete local BED copy: {name}.bed")
                    shared.inspectPackedRows(X, f[b : b + m], tmp, N, -1.0)
                    nrm += tmp
                    b += m
                if src.read(1):
                    raise OSError(f"PLINK BED size changed while copying: {name}.bed")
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
        with open(f"{pfx}.bim", buffering=1024 * 1024) as src:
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
    for i, line in enumerate(_bimLines(bfile), start=1):
        row = line.split()
        if not row:
            raise ValueError(f"Invalid BIM row {i}")
        curr = row[0]
        if curr != key:
            if curr in seen:
                raise ValueError("PLINK .bim chromosomes are not contiguous")
            if key is not None:
                chrom.append((start, count))
                if block is None and prev > first:
                    span += prev - first
                    n_int += count - start - 1
            seen.add(curr)
            key, start = curr, count
        if block is None and len(row) < 3:
            raise ValueError("PLINK .bim lacks genetic-map positions. Use --bootstrap-block")
        if block is None:
            try:
                cm = float(row[2])
            except ValueError as err:
                raise ValueError(
                    "PLINK .bim has invalid genetic-map positions. Use --bootstrap-block"
                ) from err
            if not np.isfinite(cm):
                raise ValueError(
                    "PLINK .bim has invalid genetic-map positions. Use --bootstrap-block"
                )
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
        chrom.append((start, count))
        if block is None and prev > first:
            span += prev - first
            n_int += count - start - 1
    if count != M:
        raise ValueError("PLINK .bim marker count does not match the genotype matrix")
    if block is None:
        if span <= 0.0 or n_int == 0:
            raise ValueError("PLINK .bim lacks a genetic map. Use --bootstrap-block in SNPs")
        block = round(1.0 + defaults.BOOT_BLOCK_CM * n_int / span)
        block = min(M, max(1, block))
    return block, tuple(chrom)


### Stream metadata tokens without copying likelihoods
def _byteFields(line, limit=None):
    n = len(line)
    i = 0
    count = 0
    while i < n:
        while i < n and line[i] <= 32:
            i += 1
        if i == n:
            return
        j = i + 1
        while j < n and line[j] > 32:
            j += 1
        yield line[i:j]
        count += 1
        if count == limit:
            return
        i = j


### Validate one ANGSD Beagle sample header
def _beagleSamples(header, names=False):
    if not names:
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
            try:
                labels.append(a.decode())
            except UnicodeDecodeError as err:
                raise ValueError("Invalid text encoding in ANGSD Beagle header") from err
        N += 1
    if N == 0:
        raise ValueError("Invalid ANGSD Beagle header")
    return labels if names else N


### Describe the Beagle source used to validate a binary cache
def _beagleKey(beagle):
    # Validate cache identity without rereading the compressed source
    key = fileKey(beagle)
    key["source"] = key.pop("path")
    return {"version": defaults.LIKELIHOOD_CACHE_VERSION, **key}


### Record the cache file identity
def _likelihoodCacheKey(cache):
    return {f"cache_{k}": v for k, v in fileKey(cache).items() if k != "path"}


### Stage a bucket likelihood cache without mapping the original file
def _localLikelihoods(cache, shape, size, run):
    M, N, _ = shape
    m = defaults.initializationMarkerCount(M)
    reserve = (12 * m * N if m < M else 0) + min(size, 1 << 30)
    with _scratchFile(
        size, run, reserve=reserve, prefix=".fastmixture2-input-", buffering=0
    ) as out:
        r = max(1, min(size, defaults.INPUT_COPY_BYTES))
        B = X = np.empty(r, np.uint8)
        with open(cache, "rb") as src:
            for b in range(0, size, r):
                X = B[: min(r, size - b)]
                if src.readinto(X) != X.nbytes or out.write(X) != X.nbytes:
                    raise OSError(f"Incomplete local likelihood copy: {cache}")
            if src.read(1):
                raise OSError(f"Likelihood cache size changed while copying: {cache}")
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
            if dims != shape or order or dt != np.float32:
                return None
            L = np.memmap(out, mode="r", dtype=dt, offset=out.tell(), shape=shape)
        except (EOFError, OverflowError, TypeError, ValueError):
            return None
    if run is not None and (log := run.get("scratch_log", run.get("log"))) is not None:
        log("Input cache: local float32 likelihoods")
    return L


### Open a valid three-likelihood cache when available
def _openLikelihoodCache(cache, key, run=None):
    if cache is None:
        return None
    meta = f"{cache}.json"
    try:
        with open(meta, "r") as src:
            saved = json.load(src)
        if not isinstance(saved, dict):
            return None
        if any(saved.get(name) != value for name, value in key.items()):
            return None
        cache_key = _likelihoodCacheKey(cache)
        if any(saved.get(name) != value for name, value in cache_key.items()):
            return None
        M, N = int(saved["markers"]), int(saved["samples"])
        _validateDimensions(M, N)
        if cache_key["cache_size"] < 12 * M * N:
            return None
    except (EOFError, KeyError, OSError, OverflowError, TypeError, ValueError):
        return None
    shape = (M, N, 3)
    if _bucketPath(cache):
        L = _localLikelihoods(cache, shape, cache_key["cache_size"], run)
    else:
        try:
            L = np.load(cache, mmap_mode="r", allow_pickle=False)
        except (EOFError, OSError, OverflowError, TypeError, ValueError):
            return None
    try:
        if _likelihoodCacheKey(cache) != cache_key:
            return None
    except OSError:
        return None
    if not isinstance(L, np.ndarray):
        close = getattr(L, "close", None)
        if close is not None:
            close()
        return None
    # Matching metadata identifies the validated cache generation
    if L.dtype != np.float32 or L.shape != shape or not L.flags.c_contiguous:
        return None
    return L, cache_key


### Reuse pooled frequencies from the matching cache generation
def _readFrequencyCache(cache, M, key):
    pth = f"{cache}.freq.npy"
    try:
        with open(f"{cache}.json") as src:
            saved = json.load(src)
        if any(saved.get(name) != val for name, val in key.items()):
            return None
        freq = saved.get("frequencies", {})
        if freq.get("version") != defaults.LIKELIHOOD_FREQUENCY_VERSION:
            return None
        freq_key = _likelihoodCacheKey(pth)
        if any(freq.get(name) != val for name, val in freq_key.items()):
            return None
        f = np.load(pth, mmap_mode="r", allow_pickle=False)
        if _likelihoodCacheKey(pth) != freq_key:
            return None
        if not isinstance(f, np.ndarray):
            f.close()
            return None
        if f.dtype != np.float32 or f.shape != (M,):
            return None

        # Accept the empty-marker sentinel or frequencies in [0, 1]
        if not np.all(np.isfinite(f)) or np.any((f != -1.0) & ((f < 0.0) | (f > 1.0))):
            return None
        return np.array(f, copy=True)
    except (OSError, EOFError, ValueError, TypeError, AttributeError):
        return None


### Cache pooled frequencies separately from likelihoods
def _saveFrequencyCache(G, f):
    info = G.get("frequency_cache") if isLikelihood(G) else None
    if info is None or isFoldMasked(G):
        return
    cache, key = info
    pth = f"{cache}.freq.npy"
    tmp = None
    try:
        if _likelihoodCacheKey(cache) != key:
            return
        with open(f"{cache}.json") as src:
            saved = json.load(src)
        if any(saved.get(name) != val for name, val in key.items()):
            return
        if _readFrequencyCache(cache, f.size, key) is not None:
            return
        fd, tmp = _tempFile(pth)
        with os.fdopen(fd, "wb") as out:
            np.save(out, f, allow_pickle=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, pth)
        tmp = None
        if _likelihoodCacheKey(cache) != key:
            return
        saved["frequencies"] = {
            "version": defaults.LIKELIHOOD_FREQUENCY_VERSION,
            **_likelihoodCacheKey(pth),
        }
        _writeLikelihoodMeta(cache, saved)
    except (OSError, ValueError, TypeError, AttributeError):
        # Frequency reuse is optional even when an existing cache is read-only
        pass
    finally:
        if tmp is not None:
            with suppress(FileNotFoundError):
                os.unlink(tmp)


### Atomically save likelihood-cache metadata
def _writeLikelihoodMeta(cache, key):
    meta = f"{cache}.json"
    fd, tmp = _tempFile(meta)
    try:
        key = {**_likelihoodCacheKey(cache), **key}
        with os.fdopen(fd, "w") as out:
            json.dump(key, out, sort_keys=True)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, meta)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


### Parse one Beagle marker in counted-allele order
def _beagleVariant(line, i):
    fields = tuple(_byteFields(line, 3))
    if len(fields) < 3:
        raise ValueError(f"Invalid Beagle marker row {i}")
    return fields[0], fields[2].upper(), fields[1].upper()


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


### Parse one Beagle stream into fixed-header binary storage
def _writeBeagleData(beagle, out, meta=None):
    with gzip.open(beagle, "rb") as src:
        N = _beagleSamples(src.readline())
        _validateDimensions(1, N)
        rows = max(1, defaults.LIKELIHOOD_PARSE_BLOCK_BYTES // (12 * N))
        X = np.empty((rows, N, 3), dtype=np.float32)
        seen = np.zeros(N, dtype=np.uint8)
        _writeLikelihoodHeader(out, 0, N)
        M = 0
        for line in src:
            if M == _KERNEL_DIMENSION_LIMIT:
                raise ValueError("Genotype dimensions exceed the signed 32-bit kernel limit")
            i = M % rows
            if shared.parseLikelihoodLine(X[i], line, seen):
                raise ValueError(f"Invalid Beagle likelihoods on marker row {M + 2}")
            if meta is not None:
                row = _beagleVariant(line, M + 2)
                try:
                    for val in row:
                        val.decode()
                except UnicodeDecodeError as err:
                    raise ValueError(f"Invalid text encoding on Beagle marker row {M + 2}") from err
                meta.write(b"\t".join(row) + b"\n")
            M += 1
            if M % rows == 0:
                X.tofile(out)
        if M == 0:
            raise ValueError("Beagle input contains no markers")
        if np.min(seen) == 0:
            raise ValueError("At least one sample has no informative genotype likelihoods")
        if M % rows:
            X[: M % rows].tofile(out)
        _writeLikelihoodHeader(out, M, N)
    return M, N


### Parse Beagle input into temporary binary storage
def _temporaryBeagle(beagle, meta=None, run=None):
    with _scratchFile(None, run, prefix=".fastmixture2-gl-", buffering=0) as out:
        M, N = _writeBeagleData(beagle, out, meta)
        L = np.memmap(
            out,
            mode="r",
            dtype=np.float32,
            offset=defaults.LIKELIHOOD_CACHE_HEADER_BYTES,
            shape=(M, N, 3),
        )
        if L.nbytes < defaults.MEMMAP_THRESHOLD_BYTES:
            L = np.array(L, copy=True, order="C")
        return L, M, N


### Parse and atomically cache Beagle input in one pass
def _cacheBeagle(beagle, cache, meta=None, run=None):
    fd, tmp = _tempFile(cache)
    try:
        with os.fdopen(fd, "w+b", buffering=0) as out:
            M, N = _writeBeagleData(beagle, out, meta)
            os.fsync(out.fileno())

        # Remove old metadata before replacing the cache
        with suppress(FileNotFoundError):
            os.unlink(f"{cache}.json")
        os.replace(tmp, cache)
        tmp = None
        key = _likelihoodCacheKey(cache)
        L = (
            _localLikelihoods(cache, (M, N, 3), key["cache_size"], run)
            if _bucketPath(cache)
            else np.load(cache, mmap_mode="r", allow_pickle=False)
        )
        if L is None:
            raise ValueError(f"Invalid likelihood cache: {cache}")
        checkKey(key, _likelihoodCacheKey(cache), "Likelihood cache changed while reading", cache)
        return L, M, N, key
    finally:
        if tmp is not None:
            with suppress(FileNotFoundError):
                os.unlink(tmp)


### Read one gzipped ANGSD Beagle dataset with an optional cache
def readBeagle(beagle, cache=None, meta=None, run=None):
    try:
        if meta is not None:
            meta.seek(0)
            meta.truncate()

        src_key = _beagleKey(beagle)
        loaded = _openLikelihoodCache(cache, src_key, run)
        cached = loaded is not None
        if cached:
            L, key = loaded
            M, N = L.shape[:2]
        elif cache is None:
            L, M, N = _temporaryBeagle(beagle, meta, run)
        else:
            L, M, N, key = _cacheBeagle(beagle, cache, meta, run)
            _writeLikelihoodMeta(cache, {**src_key, **key, "markers": M, "samples": N})
        freq = None
        if cache is not None:
            freq = _readFrequencyCache(cache, M, key)
            checkKey(
                key, _likelihoodCacheKey(cache), "Likelihood cache changed while reading", cache
            )

        # Detect replacement during cache validation or parsing
        checkKey(src_key, _beagleKey(beagle), "Beagle input changed while reading", beagle)
        if meta is not None:
            meta.seek(0)
        G = likelihoodData(L, mapped=isinstance(L, np.memmap), check=False)
        if cache is not None:
            G["frequency_cache"] = (cache, key)
            G["cache_key"] = {
                "path": os.path.realpath(cache),
                **{k.removeprefix("cache_"): v for k, v in key.items()},
            }
        bucket = tuple(
            os.path.realpath(p) for p in (beagle, cache) if p is not None and _bucketPath(p)
        )
        if bucket:
            G["staged"] = bucket
        if freq is not None:
            G["freq"] = freq
        q_nrm = np.full(N, 2.0 * M)
        return G, q_nrm, M, N, cached
    except (EOFError, gzip.BadGzipFile, zlib.error) as err:
        raise ValueError("Invalid compressed Beagle file") from err


### Read the first nonempty text row and its physical line number
def _textHeader(pth):
    with open(pth, "r", buffering=1024 * 1024) as src:
        for i, line in enumerate(src, start=1):
            fields = line.split()
            if fields:
                return fields, i
    raise ValueError(f"No data found in {pth}")


### Stream FID/IID in physical genotype sample order
def sampleRows(bfile=None, beagle=None):
    if (bfile is None) == (beagle is None):
        raise ValueError("Sample metadata require exactly one genotype source")
    if bfile is not None:
        pth = f"{plink.prefixes(bfile)[0]}.fam"
        with open(pth, "r", buffering=1024 * 1024) as src:
            for i, line in enumerate(src, start=1):
                fields = line.split()
                if len(fields) < 2:
                    raise ValueError(f"Invalid FAM row {i}")
                yield fields[0], fields[1]
        return

    with gzip.open(beagle, "rb") as src:
        labels = _beagleSamples(src.readline(), names=True)
    for label in labels:
        yield label, label


### Stream SNP and counted-allele metadata in physical marker order
def variantRows(bfile=None, beagle=None, meta=None):
    if sum(src is not None for src in (bfile, beagle, meta)) != 1:
        raise ValueError("Variant metadata require exactly one genotype source")
    if bfile is not None:
        for i, line in enumerate(_bimLines(bfile), start=1):
            fields = line.split()
            if len(fields) < 6:
                raise ValueError(f"Invalid BIM row {i}")
            yield fields[1], fields[4].upper(), fields[5].upper()
        return

    if meta is not None:
        meta.seek(0)
        for i, line in enumerate(meta, start=1):
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"Invalid cached Beagle marker row {i}")
            yield tuple(field.decode() for field in fields)
        return

    with gzip.open(beagle, "rb") as src:
        _beagleSamples(src.readline())
        for i, line in enumerate(src, start=2):
            # Beagle counts allele2. PLINK counts A1
            yield tuple(field.decode() for field in _beagleVariant(line, i))


### Resolve one frequency row against the target counted allele
def _alleleFlip(t_a1, t_a2, p_a1, p_a2):
    t1, t2 = t_a1.upper(), t_a2.upper()
    p1, p2 = p_a1.upper(), p_a2.upper()
    ambig = _BASE_COMPLEMENT.get(t1) == t2
    if p1 == t1 and p2 == t2:
        return False, ambig
    if p1 == t2 and p2 == t1:
        return True, ambig
    p1, p2 = _BASE_COMPLEMENT.get(p1), _BASE_COMPLEMENT.get(p2)
    if p1 is None or p2 is None:
        raise ValueError("Alleles do not match")
    if p1 == t1 and p2 == t2:
        return False, ambig
    if p1 == t2 and p2 == t1:
        return True, ambig
    raise ValueError("Alleles do not match")


### Recognize the SNP/A1/A2 projection header
def _isProjectionHeader(header):
    return len(header) >= 3 and tuple(x.upper() for x in header[:3]) == ("SNP", "A1", "A2")


### Detect an annotated projection file
def projectionAnnotated(pth):
    header, _ = _textHeader(pth)
    return _isProjectionHeader(header)


### Validate annotated supervision against physical sample order
def _validateSupervision(pth, rows, skip, N):
    if rows is None:
        raise ValueError("Annotated supervision requires genotype sample metadata")
    ref = iter(rows)
    count = 0
    missing = object()
    with open(pth, "r", buffering=1024 * 1024) as src:
        for _ in range(skip):
            next(src, None)
        for i, line in enumerate(src, start=skip + 1):
            fields = line.split()
            if not fields:
                continue
            row = next(ref, missing)
            if len(fields) != 3:
                raise ValueError(f"Invalid annotated supervision row {i}")
            if row is missing or (fields[0], fields[1]) != row:
                raise ValueError("FID/IID or sample order differ in supervision file")
            count += 1
    if count != N or next(ref, missing) is not missing:
        raise ValueError("Supervision and genotype samples differ in length")


### Read plain or FID/IID-annotated supervision labels
def readSupervision(pth, N, rows=None):
    header, skip = _textHeader(pth)
    info = len(header) >= 2 and tuple(x.upper() for x in header[:2]) == ("FID", "IID")
    if info:
        if len(header) != 3:
            raise ValueError("Annotated supervision requires FID, IID, and POP columns")
        y = np.loadtxt(pth, dtype=np.int64, usecols=2, skiprows=skip, ndmin=1)
        _validateSupervision(pth, rows, skip, N)
    else:
        y = np.loadtxt(pth, dtype=np.int64, ndmin=1)
    if y.shape != (N,):
        raise ValueError("Supervision file does not match the sample count")
    return y, info


### Validate and orient annotated frequencies against physical marker order
def _alignProjection(pth, P, rows, skip, allow_ambiguous=False):
    if rows is None:
        raise ValueError("Annotated projection requires genotype variant metadata")
    ref = iter(rows)
    missing = object()
    count = 0
    flips = 0
    n_amb = 0
    with open(pth, "r", buffering=1024 * 1024) as src:
        for _ in range(skip):
            next(src, None)
        for i, line in enumerate(src, start=skip + 1):
            fields = line.split()
            if not fields:
                continue
            row = next(ref, missing)
            if len(fields) != P.shape[1] + 3:
                raise ValueError(f"Invalid annotated projection row {i}")
            if row is missing or fields[0] != row[0]:
                raise ValueError("SNP identifiers or variant order differ in projection file")
            try:
                flip, ambig = _alleleFlip(row[1], row[2], fields[1], fields[2])
            except ValueError as err:
                raise ValueError(f"Projection alleles differ at {row[0]}") from err

            # Complementary allele pairs cannot identify strand orientation
            if ambig:
                if not allow_ambiguous:
                    raise ValueError(
                        f"Strand-ambiguous projection variant {row[0]}. "
                        "remove it or use --allow-ambiguous"
                    )
                n_amb += 1
            if flip:
                P[count] = 1.0 - P[count]
                flips += 1
            count += 1
    if count != P.shape[0] or next(ref, missing) is not missing:
        raise ValueError("Projection and genotype variants differ in length")
    return flips, n_amb


### Read plain or SNP/A1/A2-annotated ancestral frequencies
def readProjection(pth, M, K, rows=None, allow_ambiguous=False):
    header, skip = _textHeader(pth)
    info = _isProjectionHeader(header)
    if allow_ambiguous and not info:
        raise ValueError("--allow-ambiguous requires an annotated projection file")
    if info:
        if len(header) != K + 3 or len(set(header[3:])) != K:
            raise ValueError(f"Annotated projection requires SNP, A1, A2, and {K} populations")
        pops = tuple(header[3:])
        P = np.loadtxt(pth, dtype=float, usecols=range(3, K + 3), skiprows=skip, ndmin=2)
    else:
        pops = None
        P = np.loadtxt(pth, dtype=float, ndmin=2)
    if P.shape != (M, K):
        raise ValueError(f"Projection P matrix must have shape ({M}, {K})")
    lo, hi = float(np.min(P)), float(np.max(P))
    if not (0.0 <= lo and hi <= 1.0):
        raise ValueError("Projection frequencies must lie between zero and one")
    if info:
        flips, n_amb = _alignProjection(pth, P, rows, skip, allow_ambiguous)
    else:
        flips, n_amb = None, None
    return np.ascontiguousarray(P), flips, n_amb, pops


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
    from fastmixture2 import kernels

    K = defaults.validateK(K)
    M, N, gl = kernels.validateStorage(G)
    if K > min(M, N):
        raise ValueError("K exceeds the data matrix dimensions")
    if run is not None:
        run.pop("init", None)
    f = np.empty(M, dtype=np.float32)
    kernels.estimateFreq(G, f, empty=-1.0)
    _saveFrequencyCache(G, f)
    prepareFrequencies(f, strict)
    if K == 1:
        return np.clip(f[:, None].astype(float), 1e-5, 1.0 - 1e-5), np.ones((N, 1))

    log = None if run is None else run.get("log")
    refine = _subsetMarkers(G, run)
    m = defaults.initializationMarkerCount(M)
    seed = None if run is None else run.get("seed")
    s = initializationMarkers(M, m, rng, seed) if m < M else None
    c = defaults.svdMarkerChunk(N)
    U, S, V = randomSVD(G, f, K - 1, m, c, defaults.SVD_POWER_ITERATIONS, rng, s)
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
    z = rng.uniform(0.25, 0.75, len(Q))
    Q[:, v] = Q[:, c] * z
    Q[:, c] *= 1.0 - z
    np.clip(P[:, c] - d, 1e-5, 1.0 - 1e-5, out=P[:, v])
    np.clip(P[:, c] + d, 1e-5, 1.0 - 1e-5, out=P[:, c])


### Gather selected rows within the copy budget
def _subsetData(G, s, limit, order=None, run=None):
    X = G["data"]
    gl = isLikelihood(G)
    shape, dt, size = plink.layout(X)
    row = size // shape[0]
    shape = (len(s), *shape[1:])
    mapped = len(s) * row > limit
    if mapped or order is not None:
        r = max(
            1, min(defaults.SVD_CHUNK_MARKERS, limit // ((8 if order is not None else 1) * row))
        )
        out = (
            _scratchFile(len(s) * row, run, prefix=".fastmixture2-init-", buffering=0)
            if mapped
            else None
        )
        try:
            Y = None if mapped else np.empty(shape, dtype=dt)
            for b in range(0, len(s), r):
                e = min(b + r, len(s))
                x = plink.takeRows(X, s[b:e])
                if order is not None:
                    if gl:
                        x = np.ascontiguousarray(x[:, order])
                    else:
                        z = np.full(x.shape, 0x55, dtype=np.uint8)
                        for j in range(4):
                            idx = order[j::4]
                            code = (x[:, idx // 4] >> (2 * (idx % 4)).astype(np.uint8)) & 3
                            block = z[:, : len(idx)]
                            block &= np.uint8(255 ^ (3 << (2 * j)))
                            block |= code << (2 * j)
                        x = z
                        del z, block, code
                if mapped:
                    x.tofile(out)
                else:
                    Y[b:e] = x
                del x
            X = np.memmap(out, mode="r", dtype=dt, shape=shape) if mapped else Y
        finally:
            if out is not None:
                out.close()
    else:
        X = plink.takeRows(X, s)
    if gl:
        return likelihoodData(X, mapped=mapped, check=False)
    return packedGenotypes(X, G["samples"], mapped=mapped)


### Split both sample panels directly within the copy budget
def _sampleData(G, s, idx, rest, limit, run=None):
    gl = isLikelihood(G)
    a, b = (len(idx), len(rest)) if gl else ((len(idx) + 3) // 4, (len(rest) + 3) // 4)
    m = len(s)
    tail, dt = ((3,), np.float32) if gl else ((), np.uint8)
    row = (12 if gl else 1) * (a + b)
    B = G["data"] if gl else nativeData(G)
    split = (
        shared.splitLikelihoodSamples if gl else partial(shared.splitSamples, rows=packedRows(G))
    )
    mapped = m * row > limit
    if mapped:
        r = max(1, min(m, defaults.SVD_CHUNK_MARKERS, limit // row))
        A, C = np.empty((r, a, *tail), dt), np.empty((r, b, *tail), dt)
        size = m * b * (12 if gl else 1)
        with (
            _scratchFile(
                m * row - size, run, reserve=size, prefix=".fastmixture2-init-", buffering=0
            ) as out,
            _scratchFile(size, run, prefix=".fastmixture2-init-", buffering=0) as other,
        ):
            for j in range(0, m, r):
                e = min(j + r, m)
                x, z = A[: e - j], C[: e - j]
                split(B, x, z, s[j:e], idx, rest)
                x.tofile(out)
                z.tofile(other)
            del A, C, x, z
            A = np.memmap(out, mode="r", dtype=dt, shape=(m, a, *tail))
            C = np.memmap(other, mode="r", dtype=dt, shape=(m, b, *tail))
    else:
        A, C = np.empty((m, a, *tail), dt), np.empty((m, b, *tail), dt)
        split(B, A, C, s, idx, rest)
    if gl:
        return likelihoodData(A, mapped=mapped, check=False), likelihoodData(
            C, mapped=mapped, check=False
        )
    return packedGenotypes(A, len(idx), mapped), packedGenotypes(C, len(rest), mapped)


### Refine selected individuals and project remaining Q at fixed P
def _refineSamples(G, P, Q, s, fit, sub, limit, rng):
    N, m = len(Q), len(s)
    n = defaults.INITIALIZATION_SAMPLES
    idx = np.sort(rng.choice(N, n, replace=False)).astype(np.uint32)
    mask = np.ones(N, dtype=bool)
    mask[idx] = False
    rest = np.flatnonzero(mask).astype(np.uint32)
    del mask
    X, Z = _sampleData(G, s, idx, rest, limit, run=sub)
    nrm = np.full(N, 2.0 * m)
    if not isLikelihood(G):
        shared.countPackedRows(X["data"], nrm[:n], n)
        shared.countPackedRows(Z["data"], nrm[n:], N - n)
        if np.min(nrm) == 0:
            return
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
    if "scratch" in opt:
        sub["scratch"] = opt["scratch"]
    if (log := opt.get("scratch_log", opt.get("log"))) is not None:
        sub["scratch_log"] = log
    if rng is not None and order is None and N > defaults.INITIALIZATION_SAMPLES:
        if "seed" in opt:
            # Keep sample selection independent of SVD/ALS draws
            rng = np.random.default_rng([opt["seed"], N, 0x53414D50, 0])
        res = _refineSamples(G, P, Q, s, fit, sub, limit, rng)
        if res is None:
            return
    else:
        X = _subsetData(G, s, limit, order=order, run=sub)
        nrm = np.full(N, 2.0 * m)
        if not isLikelihood(G):
            shared.countPackedRows(X["data"], nrm, N)
            if np.min(nrm) == 0:
                return
        y = None
        dst = Q
        if order is not None:
            Q = np.ascontiguousarray(Q[order])
            if N > 1:
                sub["n_chunk"] = defaults.sqpSampleChunk(N - N // 2, Q.shape[1])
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
    if isFoldMasked(G) or m == M or opt.get("iter", 1000) <= 0:
        return 0

    return m


### Fit full-marker frequencies at fixed ancestry proportions
def _projectP(G, f, Q):
    M, N = genotypeShape(G)
    A = np.ascontiguousarray(_projectCoef(Q).T)
    gl = isLikelihood(G)
    r = max(1, min(M, defaults.SVD_CHUNK_MARKERS, defaults.SVD_WORKSPACE_BYTES // (8 * N)))
    work = (
        None
        if gl
        else svd.packedWorkspace(M, N, Q.shape[1], True, 8 * r * N, defaults.SVD_WORKSPACE_BYTES)
    )
    if work is not None:
        P = np.empty((M, Q.shape[1]), dtype=np.float64)
        svd.packedProducts(nativeData(G), f, P, A, None, work, 2, rows=packedRows(G))
        P *= 0.5
        P += f[:, None]
        np.clip(P, 1e-5, 1.0 - 1e-5, out=P)
        return P
    X = np.empty((r, N), dtype=np.float64)
    P = np.empty((M, Q.shape[1]), dtype=np.float64)
    B, rows = nativeData(G), packedRows(G)
    for b in range(0, M, r):
        e = min(b + r, M)
        x = X[: e - b]
        p = P[b:e]
        if gl:
            _centeredChunk(G, x, f, b)
        else:
            svd.plinkChunkPacked64(B, x, f, N, b, rows=rows)
        np.matmul(x, A, out=p)
        p *= 0.5
        p += f[b:e, None]
        np.clip(p, 1e-5, 1.0 - 1e-5, out=p)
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
    fold, folds, seed = (G["fold"], G["folds"], G["fold_seed"]) if isFoldMasked(G) else (-1, 1, 0)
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
        with os.fdopen(fd, "w", buffering=8 * 1024 * 1024) as out:
            write(out, *args, **kwargs)
        os.replace(tmp, pth)
        tmp = None
    finally:
        if tmp is not None:
            with suppress(FileNotFoundError):
                os.unlink(tmp)


### Write one matrix with streamed row identifiers
def _saveInfo(pth, X, rows, head, pops, chunk):
    meta = iter(rows)
    pops = tuple(f"POP{k + 1}" for k in range(X.shape[1])) if pops is None else tuple(pops)
    if len(pops) != X.shape[1] or len(set(pops)) != len(pops):
        raise ValueError("Output population names do not match the matrix columns")
    _atomicText(pth, _writeInfo, X, meta, head, pops, chunk)


### Stream matrix rows and their identifiers to an open output
def _writeInfo(out, X, rows, head, pops, chunk):
    miss = object()
    out.write("\t".join((*head, *pops)) + "\n")
    chunk = min(chunk, max(1, 8_192 // max(1, X.shape[1])))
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


### Format matrix text in bounded blocks
def _matrixText(X, sep, chunk):
    fmt = sep.join([defaults.OUTPUT_FORMAT] * X.shape[1]) + "\n"
    n = min(chunk, max(1, 8_192 // max(1, X.shape[1])))
    if (
        shared.FIXED_TEXT
        and defaults.OUTPUT_FORMAT == "%.10f"
        and sep in (" ", "\t")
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


### Stream a plain matrix in bounded scalar blocks
def _writeMatrix(out, X, chunk):
    X = np.asarray(X)
    if X.ndim == 2 and not np.iscomplexobj(X):
        out.writelines(_matrixText(X, " ", chunk))
        return
    for b in range(0, X.shape[0], chunk):
        np.savetxt(out, X[b : b + chunk], fmt=defaults.OUTPUT_FORMAT)


### Write Q with optional FID/IID columns
def saveQ(pth, Q, rows=None, pops=None, chunk=65_536):
    if rows is None:
        _atomicText(pth, _writeMatrix, Q, chunk)
    else:
        _saveInfo(pth, Q, rows, ("FID", "IID"), pops, chunk)


### Write P with optional SNP/allele columns
def saveP(pth, P, rows=None, pops=None, chunk=65_536):
    if rows is None:
        _atomicText(pth, _writeMatrix, P, chunk)
    else:
        _saveInfo(pth, P, rows, ("SNP", "A1", "A2"), pops, chunk)


### Compute a thin SVD through its smaller Gram matrix
def eigSVD(C, K=None):
    D, V = np.linalg.eigh(np.dot(C.T, C))
    s = slice(None, None, -1) if K is None else slice(None, -(K + 1), -1)
    S = np.sqrt(np.maximum(D[s], 0.0))
    tole = np.finfo(S.dtype).eps * max(C.shape) * S[0]
    if S[-1] <= tole:
        # Fall back when the Gram route cannot recover numerical rank
        U, S, V = np.linalg.svd(C, full_matrices=False)
        n = S.shape[0] if K is None else K
        if K is not None and S[n - 1] <= np.finfo(S.dtype).eps * max(C.shape) * S[0]:
            raise ValueError("Initialization matrix is rank deficient for the selected K")
        return (
            np.ascontiguousarray(U[:, :n]),
            np.ascontiguousarray(S[:n]),
            np.ascontiguousarray(V[:n].T),
        )
    V = V[:, s]
    U = np.dot(C, V * (1.0 / S))
    return (np.ascontiguousarray(U), np.ascontiguousarray(S), np.ascontiguousarray(V))


### Compute a bounded randomized SVD of centered genotypes
def randomSVD(G, f, K, M, chunk, power, rng, s=None):
    N = genotypeShape(G)[1]
    W = (M + chunk - 1) // chunk
    a = 0.0
    L = defaults.svdWidth(M, N, K)
    H = np.zeros((N, L), dtype=np.float32)
    Ht = np.empty_like(H)

    # Retain centered rows within the SVD budget
    r = M if 4 * (M * N + L * (M + 3 * N)) <= defaults.SVD_WORKSPACE_BYTES else min(chunk, M)
    work = None
    if r < M and not isLikelihood(G) and not isFoldMasked(G):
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

    # Prime the randomized range finder
    Xw = Aw = None
    if work is not None:
        svd.packedProducts(nativeData(G), f, A, H, H, work, 0, idx=s, rows=packedRows(G))
    else:
        for w in range(W):
            m = w * chunk
            n = min(chunk, M - m)
            Xw = X[m : m + n] if cached else X[:n]
            Aw = A[m : m + n]
            _centeredChunk(G, Xw, f, m, s)
            np.dot(Xw.T, Aw, out=Ht)
            H += Ht
    Q, _, _ = eigSVD(H)
    H.fill(0.0)

    # Refine the sample-space basis with dynamic shifts
    for _ in range(power):
        if work is not None:
            svd.packedProducts(nativeData(G), f, A, Q, H, work, 1, idx=s, rows=packedRows(G))
        else:
            for w in range(W):
                m = w * chunk
                n = min(chunk, M - m)
                Xw = X[m : m + n] if cached else X[:n]
                Aw = A[m : m + n]
                if not cached:
                    _centeredChunk(G, Xw, f, m, s)
                np.dot(Xw, Q, out=Aw)
                np.dot(Xw.T, Aw, out=Ht)
                H += Ht
        if a:
            np.multiply(Q, a, out=Ht)
            H -= Ht
        Q, S, _ = eigSVD(H)
        H.fill(0.0)
        if S[-1] > a:
            a = 0.5 * (S[-1] + a)
    del H, Ht

    # Extract the requested singular vectors
    if work is not None:
        svd.packedProducts(nativeData(G), f, A, Q, None, work, 2, idx=s, rows=packedRows(G))
    else:
        for w in range(W):
            m = w * chunk
            n = min(chunk, M - m)
            Xw = X[m : m + n] if cached else X[:n]
            Aw = A[m : m + n]
            if not cached:
                _centeredChunk(G, Xw, f, m, s)
            np.dot(Xw, Q, out=Aw)
    del X, Xw, Aw, work
    U, S, V = eigSVD(A, K)
    del A
    V = np.ascontiguousarray(np.dot(Q, V))
    return U, S, V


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


### Fit ALS coefficients with float64 contractions
def _alsRegression(A, B, chunk=defaults.ALS_BLOCK_ROWS):
    AA = np.zeros((A.shape[1], A.shape[1]), dtype=np.float64)
    AB = None
    for b in range(0, A.shape[0], chunk):
        e = min(b + chunk, A.shape[0])
        a, x = _alsBlock(A, b, e), _alsBlock(B, b, e)
        if AB is None:
            AB = np.zeros((a.shape[1], x.shape[1]), dtype=np.float64)
        AA += a.T @ a
        AB += a.T @ x
    C = _alsNormal(AA, AB)
    return _alsQR(A, B, chunk) if C is None else C


### Apply ALS coefficients into float32 storage
def _alsApply(X, C, rows=None, chunk=defaults.ALS_BLOCK_ROWS):
    if rows is None:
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
    P = rng.random(size=X.shape, dtype=np.float32)
    np.clip(P, 1e-5, 1.0 - 1e-5, out=P)
    Q = _alsStep(P, W, X, svd.projectQ)

    n = 0
    for n in range(1, iter + 1):
        Q0 = Q
        P = _alsStep(Q, X, W, svd.projectP)
        Q = _alsStep(P, W, X, svd.projectQ)

        if svd.rmseQ(Q, Q0) < tole:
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

    A = _alsRegression(Q, W).T
    Z = np.ascontiguousarray(V * (1.0 / S))
    D = 0.5 * S.astype(np.float64)
    T = np.empty((min(chunk, M), N), dtype=np.float32)
    H = np.empty((min(chunk, M), r), dtype=np.float32)

    # Regenerate augmented tiles for the QR fallback
    def projected(b, e):
        X, U1 = T[: e - b], H[: e - b]
        _centeredChunk(G, X, f, b)
        np.dot(X, Z, out=U1)
        lo, hi = np.searchsorted(s, (b, e), side="left")
        U1[s[lo:hi] - b] = U[lo:hi]
        return _alsBlock((U1, D, f[b:e]), 0, e - b)

    P = np.empty((M, Q.shape[1]), dtype=np.float32)
    PP = np.zeros((Q.shape[1], Q.shape[1]), dtype=np.float64)
    PX = np.zeros((Q.shape[1], r + 1), dtype=np.float64)
    for b in range(0, M, chunk):
        e = min(b + chunk, M)
        X = projected(b, e)
        P[b:e] = X @ A
        svd.projectP(P[b:e])
        p = P[b:e].astype(np.float64)
        PP += p.T @ p
        PX += p.T @ X
    C = _alsNormal(PP, PX)
    if C is None:
        C = _alsQR(P, projected, chunk)
    del projected
    T = H = Z = None
    Q = _alsApply(W, C.T)
    svd.projectQ(Q)
    del W
    return _finishALS(P, Q, gl)
